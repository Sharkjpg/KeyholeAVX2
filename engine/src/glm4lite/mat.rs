//! A matrix of the model file as it is stored, and its products with vectors on the CPU, in one order of operations
//! whatever the packing and whatever the instruction set.
//!
//! **The order.** Row r of W times x is kept in 16 partial sums: partial l takes w_j x_j for j = l, l + 16, l + 32, ...
//! in that order, each by one fused multiply-add from zero, and the 16 are added as l + (l + 8) for l < 8, then
//! l + (l + 4), l + (l + 2), l + (l + 1). That is kquants.rs's order (its `plain` and its AVX-512 and AVX2 kernels), so
//! a K-quant matrix goes to `Kq::gemv_many` as it is, and every other packing (F32, F16, BF16, Q8_0, Q4_0, IQ4_NL,
//! Q5_1, MXFP4) is decoded a row at a time into ggml's f32 values and summed here by the same rule, on the path `simd` picks:
//! AVX-512 (a vector of 16 lanes is the 16 partials), AVX2 (two vectors of 8) or plain Rust. Each lane is a chain of
//! fused multiply-adds of its own, so the three paths give the same bits; `tests.rs` holds them to it.
//!
//! **MXFP4** (NemoChonk-Nano's experts; ggml-quants.c dequantize_row_mxfp4): 32 weights in 17 bytes, an e8m0 byte e
//! and 16 bytes of 4-bit codes, the low nibble of byte j weight j and its high nibble weight j + 16; weight =
//! kvalues_mxfp4[code] times 2^(e - 128) (ggml_e8m0_to_fp32_half, its bit patterns for e < 2 as ggml's). Each decoded
//! weight is a small integer (at most 12) times a power of two, exact in f32, so the decode has no rounding and the three
//! paths' products of an MXFP4 row are the same bits as of its f32 weights.
//!
//! **A batch of vectors gives each the bits it has alone**: a row's sum depends only on the row and the vector, and the
//! threads split the work by rows.

use crate::cpu::{iq4nl_row, q4_row, q5_1_row, q8_row};
use crate::gguf;
use crate::kquants::Kq;
use crate::mxfp4::half;
use crate::simd::{simd, Simd};
use std::sync::Arc;

/// The bytes a matrix lies in: a memory map of its file, or the file read into RAM where there is no map.
pub struct Bytes {
    ptr: *const u8,
    len: usize,
    #[cfg(not(target_os = "linux"))]
    _owned: Vec<u8>,
}

// Safety: the bytes are read-only for as long as the map lives, and the map lives as long as the Arc that holds it.
unsafe impl Send for Bytes {}
unsafe impl Sync for Bytes {}

impl Bytes {
    /// The whole file at `path`, mapped read-only (Linux) or read into RAM (elsewhere).
    pub fn open(path: &std::path::Path) -> std::io::Result<Arc<Bytes>> {
        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            let file = std::fs::File::open(path)?;
            let len = file.metadata()?.len() as usize;
            if len == 0 {
                return Ok(Arc::new(Bytes { ptr: std::ptr::NonNull::dangling().as_ptr(), len: 0 }));
            }
            // Safety: a read-only private map of an open file; the file may be closed after mmap returns.
            let ptr = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_PRIVATE, file.as_raw_fd(), 0) };
            if ptr == libc::MAP_FAILED {
                return Err(std::io::Error::last_os_error());
            }
            Ok(Arc::new(Bytes { ptr: ptr as *const u8, len }))
        }
        #[cfg(not(target_os = "linux"))]
        {
            let owned = std::fs::read(path)?;
            Ok(Arc::new(Bytes { ptr: owned.as_ptr(), len: owned.len(), _owned: owned }))
        }
    }

    /// Tells the kernel how a span of the map is to be used (Linux; elsewhere the file is in RAM already): `ram` to read
    /// it in now and keep it (MADV_WILLNEED, then mlock where the limit allows), else to read it on demand a page at a
    /// time (MADV_RANDOM: the tier on the drive). Gives whether the span is locked in RAM.
    pub fn advise(&self, start: usize, len: usize, ram: bool) -> bool {
        #[cfg(target_os = "linux")]
        {
            if len == 0 || start + len > self.len {
                return false;
            }
            let page = 4096usize;
            let a = start / page * page;
            let l = start + len - a;
            // Safety: a span of the live read-only map, page-aligned.
            unsafe {
                let p = self.ptr.add(a) as *mut libc::c_void;
                if ram {
                    libc::madvise(p, l, libc::MADV_WILLNEED);
                    return libc::mlock(p, l) == 0;
                }
                libc::munlock(p, l);
                libc::madvise(p, l, libc::MADV_RANDOM);
            }
            false
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (start, len);
            ram
        }
    }

    pub fn get(&self, start: usize, len: usize) -> &[u8] {
        assert!(start.checked_add(len).is_some_and(|end| end <= self.len), "bytes {start}..{} past the file's {}", start + len, self.len);
        // Safety: in bounds (checked above) of a map that lives as long as self.
        unsafe { std::slice::from_raw_parts(self.ptr.add(start), len) }
    }
}

impl Drop for Bytes {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if self.len > 0 {
            // Safety: the map made in `open`, unmapped once.
            unsafe { libc::munmap(self.ptr as *mut libc::c_void, self.len) };
        }
    }
}

/// The packings a matrix of this model may be in, beside the K-quants: those decoded here a row at a time.
const SMALL: [u32; 8] = [gguf::F32, gguf::F16, gguf::BF16, gguf::Q8_0, gguf::Q4_0, gguf::IQ4_NL, gguf::Q5_1, gguf::MXFP4];

/// Bytes of a row of `cols` weights of ggml type `typ`, if the engine reads that type here.
pub fn row_bytes(typ: u32, cols: usize) -> Option<usize> {
    if let Some(kq) = Kq::of(typ) {
        return (cols % 256 == 0).then(|| kq.row_bytes(cols));
    }
    let (per, bytes) = match typ {
        gguf::F32 => (1, 4),
        gguf::F16 | gguf::BF16 => (1, 2),
        gguf::Q8_0 => (32, 34),
        gguf::Q4_0 | gguf::IQ4_NL => (32, 18),
        gguf::Q5_1 => (32, 24),
        gguf::MXFP4 => (32, 17),
        _ => return None,
    };
    (cols % per == 0).then_some(cols / per * bytes)
}

/// Whether `typ` is a packing this model's products take.
pub fn readable(typ: u32) -> bool {
    Kq::of(typ).is_some() || SMALL.contains(&typ)
}

/// A matrix of `rows` rows of `cols` weights, as the file stores it.
#[derive(Clone)]
pub struct Mat {
    pub typ: u32,
    pub rows: usize,
    pub cols: usize,
    bytes: Arc<Bytes>,
    start: usize,
}

impl Mat {
    pub fn new(bytes: Arc<Bytes>, start: usize, typ: u32, rows: usize, cols: usize) -> Result<Mat, String> {
        let row = row_bytes(typ, cols).ok_or_else(|| format!("a matrix of {} with rows of {cols} weights, which this path does not read", gguf::type_name(typ)))?;
        let _ = bytes.get(start, row * rows);
        Ok(Mat { typ, rows, cols, bytes, start })
    }

    /// The matrix of rows `first..first + count`: an expert of a tensor of experts, a head's slice.
    pub fn rows(&self, first: usize, count: usize) -> Mat {
        assert!(first + count <= self.rows, "rows {first}..{} of {}", first + count, self.rows);
        let row = row_bytes(self.typ, self.cols).unwrap();
        Mat { typ: self.typ, rows: count, cols: self.cols, bytes: self.bytes.clone(), start: self.start + first * row }
    }

    /// Which matrix of which mapped file it is: the map's address, its first byte, its rows (a GPU's copy is found by it).
    pub fn key(&self) -> (usize, usize, usize) {
        (Arc::as_ptr(&self.bytes) as usize, self.start, self.rows)
    }

    /// The mapped file it lies in, and where (the tiers advise the kernel of its pages by them).
    pub fn span(&self) -> (Arc<Bytes>, usize, usize) {
        (self.bytes.clone(), self.start, row_bytes(self.typ, self.cols).unwrap() * self.rows)
    }

    /// Its bytes as stored.
    pub fn raw(&self) -> &[u8] {
        self.bytes.get(self.start, row_bytes(self.typ, self.cols).unwrap() * self.rows)
    }

    /// Row r's weights, as ggml's dequantize_row gives them.
    pub fn row(&self, r: usize, out: &mut [f32]) {
        assert_eq!(out.len(), self.cols);
        let rb = row_bytes(self.typ, self.cols).unwrap();
        let b = &self.raw()[r * rb..(r + 1) * rb];
        decode(self.typ, b, out);
    }

    /// Every weight, row after row: the norms' vectors and the tables of a few rows.
    pub fn all(&self) -> Vec<f32> {
        let mut out = vec![0f32; self.rows * self.cols];
        out.chunks_exact_mut(self.cols).enumerate().for_each(|(r, o)| self.row(r, o));
        out
    }

    /// y = W x.
    pub fn gemv(&self, x: &[f32], y: &mut [f32]) {
        self.gemv_many(&[x], &mut [y]);
    }

    /// ys[i] = W xs[i], each the bits `gemv` gives it alone, on the engine's threads where the matrix is large.
    pub fn gemv_many(&self, xs: &[&[f32]], ys: &mut [&mut [f32]]) {
        assert!(xs.len() == ys.len() && xs.iter().all(|x| x.len() == self.cols) && ys.iter().all(|y| y.len() == self.rows), "a matrix of {} x {} and vectors that do not fit it", self.rows, self.cols);
        assert!(self.cols % 16 == 0, "a product needs rows of a multiple of 16 weights, and these are {}", self.cols);
        if xs.is_empty() {
            return;
        }
        let raw = self.raw();
        if let Some(kq) = Kq::of(self.typ) {
            if self.rows * self.cols >= 1 << 20 {
                kq.matmul(raw, xs, ys);
            } else {
                kq.gemv_many(raw, xs, ys);
            }
            return;
        }
        let rb = row_bytes(self.typ, self.cols).unwrap();
        let outs: Vec<usize> = ys.iter_mut().map(|y| y.as_mut_ptr() as usize).collect();
        let task = 64;
        let work = |t: usize| {
            let r0 = t * task;
            let r1 = (r0 + task).min(self.rows);
            let mut w = vec![0f32; self.cols];
            for r in r0..r1 {
                decode(self.typ, &raw[r * rb..(r + 1) * rb], &mut w);
                for (x, &y) in xs.iter().zip(&outs) {
                    // Safety: each task writes rows r0..r1 of every output, and no other task does.
                    unsafe { *(y as *mut f32).add(r) = dot16(&w, x) };
                }
            }
        };
        let tasks = self.rows.div_ceil(task);
        if self.rows * self.cols >= 1 << 20 {
            crate::cpu::run(tasks, &work);
        } else {
            (0..tasks).for_each(work);
        }
    }
}

/// A row of `typ` as ggml's f32 weights.
pub fn decode(typ: u32, b: &[u8], out: &mut [f32]) {
    if let Some(kq) = Kq::of(typ) {
        return kq.dequantize(b, out);
    }
    match typ {
        gguf::F32 => out.iter_mut().zip(b.chunks_exact(4)).for_each(|(o, c)| *o = f32::from_le_bytes(c.try_into().unwrap())),
        gguf::F16 => out.iter_mut().zip(b.chunks_exact(2)).for_each(|(o, c)| *o = half(u16::from_le_bytes([c[0], c[1]]))),
        gguf::BF16 => out.iter_mut().zip(b.chunks_exact(2)).for_each(|(o, c)| *o = f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)),
        gguf::Q8_0 => out.copy_from_slice(&q8_row(b)),
        gguf::Q4_0 => out.copy_from_slice(&q4_row(b)),
        gguf::IQ4_NL => out.copy_from_slice(&iq4nl_row(b)),
        gguf::Q5_1 => out.copy_from_slice(&q5_1_row(b)),
        gguf::MXFP4 => mxfp4_row(b, out),
        t => panic!("no decode for {}", gguf::type_name(t)),
    }
}

/// MXFP4's 16 levels (ggml-common.h kvalues_mxfp4: twice E2M1's values).
pub const MXFP4_LEVELS: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// ggml_e8m0_to_fp32_half: 2^(e - 128) as ggml builds it (e < 2 by its subnormal patterns).
pub fn e8m0_half(e: u8) -> f32 {
    f32::from_bits(if e < 2 { 0x0020_0000u32 << e } else { ((e - 1) as u32) << 23 })
}

/// A row of MXFP4 blocks as ggml's f32 weights (dequantize_row_mxfp4).
pub fn mxfp4_row(b: &[u8], out: &mut [f32]) {
    assert_eq!(b.len() / 17 * 32, out.len());
    for (blk, o) in b.chunks_exact(17).zip(out.chunks_exact_mut(32)) {
        let d = e8m0_half(blk[0]);
        for j in 0..16 {
            let q = blk[1 + j];
            o[j] = MXFP4_LEVELS[(q & 15) as usize] as f32 * d;
            o[j + 16] = MXFP4_LEVELS[(q >> 4) as usize] as f32 * d;
        }
    }
}

/// w . x in the module's order (16 lanes of fused multiply-adds, then the fold), on the path `simd` picks.
pub fn dot16(w: &[f32], x: &[f32]) -> f32 {
    dot16_on(simd(), w, x)
}

/// `dot16` on a given path, for the tests that hold the three to the same bits.
pub fn dot16_on(path: Simd, w: &[f32], x: &[f32]) -> f32 {
    assert!(w.len() == x.len() && w.len() % 16 == 0, "vectors of {} and {} weights", w.len(), x.len());
    match path {
        // Safety: `simd` says this CPU has these instructions (a test asks for a path only where it does).
        Simd::Avx512 => unsafe { dot16_512(w, x) },
        Simd::Avx2 => unsafe { dot16_256(w, x) },
        Simd::Scalar => dot16_plain(w, x),
    }
}

/// The reference: each lane by `mul_add`, one rounding as the kernels' fused multiply-add.
pub fn dot16_plain(w: &[f32], x: &[f32]) -> f32 {
    let mut l = [0f32; 16];
    for (j, (w, x)) in w.iter().zip(x).enumerate() {
        l[j % 16] = w.mul_add(*x, l[j % 16]);
    }
    fold(&l)
}

/// The 16 partial sums added: l + (l + 8), then l + (l + 4), l + (l + 2), l + (l + 1) (kquants.rs `fold_plain`).
pub fn fold(l: &[f32; 16]) -> f32 {
    let a: [f32; 8] = std::array::from_fn(|i| l[i] + l[i + 8]);
    let b: [f32; 4] = std::array::from_fn(|i| a[i] + a[i + 4]);
    let c = [b[0] + b[2], b[1] + b[3]];
    c[0] + c[1]
}

#[target_feature(enable = "avx512f")]
unsafe fn dot16_512(w: &[f32], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm512_setzero_ps();
    for i in (0..w.len()).step_by(16) {
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(w.as_ptr().add(i)), _mm512_loadu_ps(x.as_ptr().add(i)), acc);
    }
    let mut l = [0f32; 16];
    _mm512_storeu_ps(l.as_mut_ptr(), acc);
    fold(&l)
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot16_256(w: &[f32], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let (mut lo, mut hi) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    for i in (0..w.len()).step_by(16) {
        lo = _mm256_fmadd_ps(_mm256_loadu_ps(w.as_ptr().add(i)), _mm256_loadu_ps(x.as_ptr().add(i)), lo);
        hi = _mm256_fmadd_ps(_mm256_loadu_ps(w.as_ptr().add(i + 8)), _mm256_loadu_ps(x.as_ptr().add(i + 8)), hi);
    }
    let mut l = [0f32; 16];
    _mm256_storeu_ps(l.as_mut_ptr(), lo);
    _mm256_storeu_ps(l.as_mut_ptr().add(8), hi);
    fold(&l)
}
