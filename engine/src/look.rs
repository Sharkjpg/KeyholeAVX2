//! The first look over the drafting head's list (qwen4_kernels/look.rs), what the CPU makes for it at the load: the
//! directions that the list's rows are looked at along, and each row's numbers there in 4 bits.
//!
//! A draft step needs the ten most likely of the list's tokens, and to find them its output product read every row of the
//! head's output matrix whole, a third of the step's time. A row's product with h is, but for a small rest, that of the two
//! along the directions in which the rows that matter lie: those of the largest eigenvalues of the rows' own second moments,
//! the common tokens' rows (the first by number) weighed more. So h goes along LOOK_DIRS of them, each row's numbers there
//! are 192 bytes for its 1,152, and only the rows that come out well above the others are computed whole. The model checks
//! every draft, so a token that a look misses is a draft not made, no other text.
//!
//! The directions come from the file's rows alone: ROUNDS times the second moments' product with as many random vectors, made
//! orthonormal each time.

use crate::qwen4_kernels::{LOOK_DIRS, LOOK_WORDS};
use crate::simd::{simd, Simd};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Products with the second moments. The head's most likely token was among the rows computed whole in 99.85, 99.92 and
/// 99.90% of 3,973 real draft steps with 2, 3 and 4, in 99.93% with the eigenvectors themselves (1.7 deviations, look.rs).
const ROUNDS: usize = 3;
/// Rows of the list taken together into the second moments.
const CHUNK: usize = 1024;

/// Which rows of a list the directions are made of, and how much each counts: of the vocabulary's first `common` tokens,
/// the list's first, those of 12,288 and every fourth behind them for four, a row the less the higher its number; and every
/// one of the control tokens behind those, up to `all`, as the first. On 3,973 real draft steps the head's most likely token
/// was as often among the rows computed whole as with every row (99.95%); with the first 16,384 alone in 99.90%.
pub fn picked(common: usize, all: usize) -> Vec<(usize, f32)> {
    const EVERY: usize = 12288;
    let weight = |number: usize| 1.0 / (number as f32 + 100.0).sqrt();
    let whole = (0..common.min(EVERY)).map(|i| (i, weight(i)));
    whole.chain((EVERY..common).step_by(4).map(|i| (i, 4.0 * weight(i)))).chain((common..all).map(|i| (i, weight(0)))).collect()
}

pub struct Directions {
    d: usize,
    /// [LOOK_DIRS][d]: a row's numbers are its products with these.
    of_rows: Vec<f32>,
    /// [LOOK_DIRS + 1][d]: and h's with these; the last is eight times the others' sum.
    of_h: Vec<f32>,
}

/// out[i * stride + j] += xs[i] . ys[j], vectors of `n` numbers, a multiple of 64.
unsafe fn dots_plain(xs: &[f32], ys: &[f32], n: usize, out: *mut f32, stride: usize) {
    for (i, x) in xs.chunks_exact(n).enumerate() {
        for (j, y) in ys.chunks_exact(n).enumerate() {
            let mut acc = [0f32; 16];
            for (a, b) in x.chunks_exact(16).zip(y.chunks_exact(16)) {
                acc.iter_mut().zip(a.iter().zip(b)).for_each(|(acc, (a, b))| *acc += a * b);
            }
            *out.add(i * stride + j) += acc.iter().sum::<f32>();
        }
    }
}

/// `dots_plain` two vectors of `xs` at a time, by AVX-512.
#[target_feature(enable = "avx512f")]
unsafe fn dots_avx512(xs: &[f32], ys: &[f32], n: usize, out: *mut f32, stride: usize) {
    use std::arch::x86_64::*;
    let (xn, yn) = (xs.len() / n, ys.len() / n);
    for i in (0..xn).step_by(2) {
        let two = i + 1 < xn;
        let (x0, x1) = (xs.as_ptr().add(i * n), xs.as_ptr().add((i + two as usize) * n));
        for j in 0..yn {
            let y = ys.as_ptr().add(j * n);
            let mut acc = [_mm512_setzero_ps(); 8];
            for k in (0..n).step_by(64) {
                for l in 0..4 {
                    let v = _mm512_loadu_ps(y.add(k + 16 * l));
                    acc[l] = _mm512_fmadd_ps(_mm512_loadu_ps(x0.add(k + 16 * l)), v, acc[l]);
                    acc[4 + l] = _mm512_fmadd_ps(_mm512_loadu_ps(x1.add(k + 16 * l)), v, acc[4 + l]);
                }
            }
            let sum = |a: [__m512; 4]| _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a[0], a[1]), _mm512_add_ps(a[2], a[3])));
            *out.add(i * stride + j) += sum([acc[0], acc[1], acc[2], acc[3]]);
            if two {
                *out.add((i + 1) * stride + j) += sum([acc[4], acc[5], acc[6], acc[7]]);
            }
        }
    }
}

/// `dots_plain` by AVX2.
#[target_feature(enable = "avx2,fma")]
unsafe fn dots_avx2(xs: &[f32], ys: &[f32], n: usize, out: *mut f32, stride: usize) {
    use std::arch::x86_64::*;
    for (i, x) in xs.chunks_exact(n).enumerate() {
        for (j, y) in ys.chunks_exact(n).enumerate() {
            let mut acc = [_mm256_setzero_ps(); 8];
            for k in (0..n).step_by(64) {
                for (l, acc) in acc.iter_mut().enumerate() {
                    *acc = _mm256_fmadd_ps(_mm256_loadu_ps(x.as_ptr().add(k + 8 * l)), _mm256_loadu_ps(y.as_ptr().add(k + 8 * l)), *acc);
                }
            }
            let mut eight = [0f32; 8];
            _mm256_storeu_ps(eight.as_mut_ptr(), acc[1..].iter().fold(acc[0], |sum, a| _mm256_add_ps(sum, *a)));
            *out.add(i * stride + j) += eight.iter().sum::<f32>();
        }
    }
}

/// `dots_plain` on this CPU's vectors.
///
/// Safety: `out` holds every place it adds to, and no other thread touches those.
unsafe fn dots(xs: &[f32], ys: &[f32], n: usize, out: *mut f32, stride: usize) {
    assert!(n % 64 == 0 && xs.len() % n == 0 && ys.len() % n == 0, "vectors of {n}");
    match simd() {
        Simd::Avx512 => dots_avx512(xs, ys, n, out, stride),
        Simd::Avx2 => dots_avx2(xs, ys, n, out, stride),
        Simd::Scalar => dots_plain(xs, ys, n, out, stride),
    }
}

/// A place that several tasks write parts of, each its own.
#[derive(Clone, Copy)]
struct Shared(*mut f32);
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

impl Shared {
    fn at(self, i: usize) -> *mut f32 {
        // Safety: the callers stay inside the vector the pointer is of.
        unsafe { self.0.add(i) }
    }
}

/// f(0), ..., f(tasks - 1) over `threads` threads of their own: a load's pool has the experts to pack meanwhile.
pub fn spread(threads: usize, tasks: usize, f: &(dyn Fn(usize) + Sync)) {
    let next = AtomicUsize::new(0);
    let work = || {
        while let Some(task) = Some(next.fetch_add(1, Ordering::Relaxed)).filter(|&task| task < tasks) {
            f(task);
        }
    };
    std::thread::scope(|scope| {
        (1..threads.min(tasks)).for_each(|_| _ = scope.spawn(work));
        work();
    });
}

/// The vectors `q` ([..][d]) made orthonormal, each against those before it `times` times.
fn orthonormal(q: &mut [f32], d: usize, times: usize) {
    for j in 0..q.len() / d {
        let (before, rest) = q.split_at_mut(j * d);
        let own = &mut rest[..d];
        for _ in 0..times {
            let mut along = vec![0f32; j];
            // Safety: `along` has a place for each vector before.
            unsafe { dots(before, own, d, along.as_mut_ptr(), 1) };
            for (v, a) in before.chunks_exact(d).zip(&along) {
                own.iter_mut().zip(v).for_each(|(o, v)| *o -= a * v);
            }
        }
        let norm = own.iter().map(|v| v * v).sum::<f32>().sqrt().max(f32::MIN_POSITIVE);
        own.iter_mut().for_each(|v| *v /= norm);
    }
}

impl Directions {
    /// Of the rows `picked` of `d` weights, each with how much it counts: `row(i, out)` decodes row i. By `threads` threads.
    pub fn of(d: usize, picked: &[(usize, f32)], row: &(dyn Fn(usize, &mut [f32]) + Sync), threads: usize) -> Directions {
        assert!(d % 64 == 0 && d >= LOOK_DIRS, "rows of {d}");
        // The rows' second moments, a chunk of them at a time: element (i, j) for j from i's block on, the others by mirroring.
        const BLOCK: usize = 64;
        let mut moments = vec![0f32; d * d];
        let (mut plain, mut weighed) = (vec![0f32; d * CHUNK], vec![0f32; d * CHUNK]); // [column][row of the chunk]
        for chunk in picked.chunks(CHUNK) {
            let (to_plain, to_weighed) = (Shared(plain.as_mut_ptr()), Shared(weighed.as_mut_ptr()));
            spread(threads, CHUNK / 16, &|task: usize| {
                let mut one = vec![0f32; d];
                for r in 16 * task..16 * (task + 1) {
                    let w = chunk.get(r).map_or(0.0, |&(i, w)| {
                        row(i, &mut one);
                        w
                    });
                    for (c, v) in one.iter().enumerate() {
                        // Safety: row r of the chunk is this task's alone.
                        unsafe {
                            *to_plain.at(c * CHUNK + r) = if w == 0.0 { 0.0 } else { *v };
                            *to_weighed.at(c * CHUNK + r) = v * w;
                        }
                    }
                }
            });
            let to = Shared(moments.as_mut_ptr());
            spread(threads, d / BLOCK, &|i: usize| {
                for j in i..d / BLOCK {
                    let block = |of: &'_ [f32], b: usize| -> *const f32 { of[b * BLOCK * CHUNK..].as_ptr() };
                    // Safety: rows i's block of `moments` are this task's alone; the two blocks lie inside their vectors.
                    unsafe { dots(std::slice::from_raw_parts(block(&weighed, i), BLOCK * CHUNK), std::slice::from_raw_parts(block(&plain, j), BLOCK * CHUNK), CHUNK, to.at(i * BLOCK * d + j * BLOCK), d) };
                }
            });
        }
        for i in 0..d {
            for j in 0..i / BLOCK * BLOCK {
                moments[i * d + j] = moments[j * d + i];
            }
        }
        // The products of the moments with `q`'s vectors.
        let through = |q: &[f32]| -> Vec<f32> {
            let mut out = vec![0f32; q.len()];
            let to = Shared(out.as_mut_ptr());
            spread(threads, d / BLOCK, &|i: usize| {
                let mut part = vec![0f32; q.len() / d * BLOCK]; // [vector][element of the block]
                // Safety: `part` has a place for each pair, and the block's elements of `out` are this task's alone.
                unsafe {
                    dots(q, &moments[i * BLOCK * d..][..BLOCK * d], d, part.as_mut_ptr(), BLOCK);
                    for (v, part) in part.chunks_exact(BLOCK).enumerate() {
                        std::ptr::copy_nonoverlapping(part.as_ptr(), to.at(v * d + i * BLOCK), BLOCK);
                    }
                }
            });
            out
        };
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut q: Vec<f32> = (0..LOOK_DIRS * d)
            .map(|_| {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                (rng >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            })
            .collect();
        for round in 0..ROUNDS {
            q = through(&q);
            orthonormal(&mut q, d, if round + 1 < ROUNDS { 1 } else { 2 });
        }
        // A row's numbers brought to a like size, the square root of their usual one taken out, so that 4 bits serve them
        // alike, and into h's.
        let sizes: Vec<f32> = through(&q).chunks_exact(d).zip(q.chunks_exact(d)).map(|(t, q)| t.iter().zip(q).map(|(t, q)| t * q).sum::<f32>().max(f32::MIN_POSITIVE).powf(0.25)).collect();
        let of_rows: Vec<f32> = q.chunks_exact(d).zip(&sizes).flat_map(|(q, s)| q.iter().map(move |v| v / s)).collect();
        let mut of_h: Vec<f32> = q.chunks_exact(d).zip(&sizes).flat_map(|(q, s)| q.iter().map(move |v| v * s)).collect();
        let last: Vec<f32> = (0..d).map(|i| 8.0 * (0..LOOK_DIRS).map(|j| of_h[j * d + i]).sum::<f32>()).collect();
        of_h.extend(last);
        Directions { d, of_rows, of_h }
    }

    /// The matrix of h's numbers along the directions, in bf16 as a file stores one: LOOK_DIRS + 1 rows of `d`.
    pub fn of_h(&self) -> Vec<u8> {
        self.of_h.iter().flat_map(|v| ((v.to_bits() + 0x8000) >> 16).to_le_bytes()[..2].to_vec()).collect()
    }

    /// The first looks of `n` rows, LOOK_WORDS words each: eight directions a word, the first four in its bytes' low halves,
    /// a number as the nearest of -7 to 7 parts of the row's largest and 8 added; then that part, the row's scale.
    /// `run(tasks, f)` has the tasks done, by this thread or several (`spread`, crate::cpu::run).
    pub fn rows(&self, n: usize, row: &(dyn Fn(usize, &mut [f32]) + Sync), run: &dyn Fn(usize, &(dyn Fn(usize) + Sync))) -> Vec<u32> {
        const MANY: usize = 32;
        let d = self.d;
        let mut out = vec![0u32; n * LOOK_WORDS];
        let to = Shared(out.as_mut_ptr() as *mut f32);
        let task = |task: usize| {
            let from = task * MANY;
            let many = MANY.min(n - from);
            let (mut rows, mut along) = (vec![0f32; many * d], vec![0f32; LOOK_DIRS * many]);
            rows.chunks_exact_mut(d).enumerate().for_each(|(r, one)| row(from + r, one));
            // Safety: `along` has a place for each pair.
            unsafe { dots(&self.of_rows, &rows, d, along.as_mut_ptr(), many) };
            for r in 0..many {
                let own = |j: usize| along[j * many + r];
                let scale = (0..LOOK_DIRS).map(|j| own(j).abs()).fold(0f32, f32::max) / 7.0;
                let code = |j: usize| if scale > 0.0 { ((own(j) / scale).round().clamp(-7.0, 7.0) + 8.0) as u32 } else { 8 };
                for w in 0..LOOK_WORDS - 1 {
                    let word = (0..4).map(|e| (code(8 * w + e) | code(8 * w + 4 + e) << 4) << (8 * e)).sum::<u32>();
                    // Safety: the row's words are this task's alone.
                    unsafe { *(to.at((from + r) * LOOK_WORDS + w) as *mut u32) = word };
                }
                unsafe { *(to.at((from + r) * LOOK_WORDS + LOOK_WORDS - 1) as *mut u32) = scale.to_bits() };
            }
        };
        match n.div_ceil(MANY) {
            1 => task(0),
            tasks => run(tasks, &task),
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn numbers(count: usize, mut s: u64) -> Vec<f32> {
        (0..count)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            })
            .collect()
    }

    /// The products of vectors are the plain ones on every path this CPU has, for an odd number of them and beside what stands
    /// in `out` already.
    #[test]
    fn dots_agree() {
        let (n, stride) = (192usize, 5usize);
        let (xs, ys) = (numbers(3 * n, 1), numbers(4 * n, 2));
        let of = |f: unsafe fn(&[f32], &[f32], usize, *mut f32, usize)| {
            let mut out = vec![1f32; 3 * stride];
            unsafe { f(&xs, &ys, n, out.as_mut_ptr(), stride) };
            out
        };
        let plain = of(dots_plain);
        let whole: f32 = xs[n..2 * n].iter().zip(&ys[2 * n..3 * n]).map(|(a, b)| a * b).sum::<f32>() + 1.0;
        assert!((plain[stride + 2] - whole).abs() < 1e-4 && plain[4] == 1.0, "{} for {whole}", plain[stride + 2]);
        let close = |of: Vec<f32>| of.iter().zip(&plain).all(|(a, b)| (a - b).abs() < 1e-4);
        assert!(!is_x86_feature_detected!("avx512f") || close(of(|xs, ys, n, out, stride| unsafe { dots_avx512(xs, ys, n, out, stride) })));
        assert!(!is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") || close(of(|xs, ys, n, out, stride| unsafe { dots_avx2(xs, ys, n, out, stride) })));
    }

    /// The rows' directions and h's undo each other, the last of h's is eight times the others' sum; and a row's codes, as the
    /// kernel reads them, give its product with a vector that lies along the directions.
    #[test]
    fn directions_and_codes() {
        let (d, n) = (448usize, 700usize);
        let rows = numbers(n * d, 3);
        let decode = |i: usize, out: &mut [f32]| out.copy_from_slice(&rows[i * d..][..d]);
        let made = Directions::of(d, &picked(n, n), &decode, 3);
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>();
        for i in 0..LOOK_DIRS {
            for j in [0, 1, i, LOOK_DIRS - 1] {
                let one = dot(&made.of_rows[i * d..][..d], &made.of_h[j * d..][..d]);
                assert!((one - (i == j) as u8 as f64).abs() < 1e-3, "{i} {j}: {one}");
            }
        }
        // A vector along the directions, its numbers there, and a row's score of them.
        let of = numbers(LOOK_DIRS, 4);
        let h: Vec<f32> = (0..d).map(|e| (0..LOOK_DIRS).map(|j| of[j] * made.of_rows[j * d + e]).sum()).collect();
        let z: Vec<f64> = made.of_h.chunks_exact(d).map(|v| dot(v, &h)).collect();
        assert!((z[LOOK_DIRS] - 8.0 * z[..LOOK_DIRS].iter().sum::<f64>()).abs() < 1e-2);
        let codes = made.rows(n, &decode, &|tasks, f| spread(2, tasks, f));
        let (mut far, mut all) = (0f64, 0f64);
        for (i, words) in codes.chunks_exact(LOOK_WORDS).enumerate() {
            let code = |j: usize| (words[j / 8] >> (8 * (j % 4) + 4 * (j % 8 / 4)) & 15) as f64;
            let score = ((0..LOOK_DIRS).map(|j| code(j) * z[j]).sum::<f64>() - z[LOOK_DIRS]) * f32::from_bits(words[LOOK_WORDS - 1]) as f64;
            let whole = dot(&rows[i * d..][..d], &h);
            (far, all) = (far + (score - whole).powi(2), all + whole * whole);
        }
        assert!((far / all).sqrt() < 0.2, "the scores are {} off", (far / all).sqrt());
        assert_eq!((picked(20_000, 20_040).len(), picked(500, 540)[539]), (12288 + 1928 + 40, (539, 0.1)));
    }
}
