//! The rows the CPU reads from the model's file: each token's embedding and its n-gram rows.

use super::*;

/// Reads of the embedding and n-gram rows at once, each on its own unbuffered handle (`rows`).
/// A read of a page waits some 150 us for the drive, so the reads in flight set the pace: a
/// pair of Qwen4-35B-A3B's pieces (2,048 positions, 32,768 rows of its n-gram table) waited
/// 320 to 520 ms for them before its first layer with 16.
const ROW_READS: usize = 64;
pub(super) const PAGE: usize = 4096;
const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;

/// A page of the file, aligned as unbuffered reads need.
#[repr(C, align(4096))]
struct Page([u8; PAGE]);

/// The reads of the embedding and n-gram rows (`Qwen4::rows_ask`): ROW_READS threads, each with
/// an unbuffered handle of its own on the file (Windows serializes the reads made through one
/// synchronous handle). `start` returns at once and `finish` waits for the last of them: a
/// step's n-gram rows are on their way while its first layer runs, and they are not on the
/// experts' pool, which that layer needs.
pub(super) struct RowReads {
    line: std::sync::Arc<(std::sync::Mutex<RowLine>, std::sync::Condvar, std::sync::Condvar)>, // the line; a wake for the readers; one for `finish`
}

/// The reads no thread has taken yet (where in the file, bytes, where in `got`), what was read
/// so far, the rows asked for again (where in `got` the first is, where this one goes, bytes),
/// how many reads are not done, the first error, and whether the model is gone.
#[derive(Default)]
struct RowLine {
    waiting: Vec<(u64, usize, usize)>,
    got: Vec<u8>,
    again: Vec<(usize, usize, usize)>,
    left: usize,
    failed: Option<io::Error>,
    closed: bool,
}

impl RowReads {
    pub(super) fn new(path: &Path) -> io::Result<RowReads> {
        let line = std::sync::Arc::new((std::sync::Mutex::new(RowLine::default()), std::sync::Condvar::new(), std::sync::Condvar::new()));
        for _ in 0..ROW_READS {
            let file = OpenOptions::new().read(true).custom_flags(FILE_FLAG_NO_BUFFERING).open(path)?;
            let line = line.clone();
            std::thread::spawn(move || {
                let mut pages: Vec<Page> = (0..2).map(|_| Page([0; PAGE])).collect(); // a row spans at most two
                // Safety: the pages are one allocation of plain bytes, aligned as unbuffered reads need.
                let buffer = unsafe { std::slice::from_raw_parts_mut(pages.as_mut_ptr() as *mut u8, 2 * PAGE) };
                let (lock, wake, done) = &*line;
                loop {
                    let (at, n, to) = {
                        let mut line = lock.lock().unwrap();
                        loop {
                            if let Some(read) = line.waiting.pop() {
                                break read;
                            }
                            if line.closed {
                                return;
                            }
                            line = wake.wait(line).unwrap();
                        }
                    };
                    let skew = (at % PAGE as u64) as usize;
                    let read = file.seek_read(&mut buffer[..(skew + n).div_ceil(PAGE) * PAGE], at - skew as u64);
                    let mut line = lock.lock().unwrap();
                    match read {
                        Ok(got) if got >= skew + n => line.got[to..to + n].copy_from_slice(&buffer[skew..skew + n]),
                        Ok(got) => line.failed = Some(io::Error::new(io::ErrorKind::UnexpectedEof, format!("{got} bytes at {at}"))),
                        Err(e) => line.failed = Some(e),
                    }
                    line.left -= 1;
                    if line.left == 0 {
                        done.notify_all();
                    }
                }
            });
        }
        Ok(RowReads { line })
    }

    /// Starts these reads (where in the file, bytes). Reads that a run which failed half way
    /// left untaken are waited for first and dropped.
    fn start(&self, reads: &[(u64, usize)]) {
        let (lock, wake, done) = &*self.line;
        let mut line = lock.lock().unwrap();
        while line.left > 0 {
            line = done.wait(line).unwrap();
        }
        line.failed = None;
        let starts: Vec<usize> = reads.iter().scan(0, |at, &(_, n)| Some(std::mem::replace(at, *at + n))).collect();
        line.got = vec![0; reads.iter().map(|r| r.1).sum()];
        // A row asked for again (an n-gram the text repeats: 28 to 40% of a chat's rows in
        // pieces of 2,048) is read once, and copied where the others go once it is (`finish`).
        let mut first: std::collections::HashMap<(u64, usize), usize> = std::collections::HashMap::new();
        let (mut waiting, mut again) = (vec![], vec![]);
        for (&(at, n), to) in reads.iter().zip(starts) {
            match first.entry((at, n)) {
                std::collections::hash_map::Entry::Occupied(e) => again.push((*e.get(), to, n)),
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(to);
                    waiting.push((at, n, to));
                }
            }
        }
        line.left = waiting.len();
        (line.waiting, line.again) = (waiting, again);
        drop(line);
        wake.notify_all();
    }

    /// What the reads started last read, end to end in their order, once all are done.
    pub(super) fn finish(&self) -> io::Result<Vec<u8>> {
        let (lock, _, done) = &*self.line;
        let mut line = lock.lock().unwrap();
        while line.left > 0 {
            line = done.wait(line).unwrap();
        }
        match line.failed.take() {
            Some(e) => Err(e),
            None => {
                let mut got = std::mem::take(&mut line.got);
                for (from, to, n) in std::mem::take(&mut line.again) {
                    got.copy_within(from..from + n, to);
                }
                Ok(got)
            }
        }
    }
}

impl Drop for RowReads {
    fn drop(&mut self) {
        self.line.0.lock().unwrap().closed = true;
        self.line.1.notify_all();
    }
}

/// The n-gram lookup's constants (sections 3 and 8).
pub(super) struct Ngram {
    pub(super) multipliers: Vec<u64>,
    pub(super) sizes: Vec<u64>,   // P_h
    pub(super) offsets: Vec<u64>, // O_h
    pub(super) per: usize,        // heads per n-gram size
    pub(super) width: usize,      // weights in a head's row
    pub(super) reset: u32,        // the token that cuts the context before it
    pub(super) table: u64,        // file offset of per_layer_token_embd, in its file
    pub(super) typ: u32,          // its rows' ggml type: Q8_0 (Qwen4-35B-A3B's), Q4_0 (Flash-Next's), IQ4_NL or Q5_1 (unsloth's files of Qwen4-35B-A3B)
}

impl Ngram {
    /// Bytes of a head's row in the table.
    pub(super) fn row_bytes(&self) -> usize {
        self.width / 32 * match self.typ {
            gguf::Q8_0 => 34,
            gguf::Q5_1 => 24,
            _ => 18,
        }
    }

    /// A head's row, `row_bytes` as stored, to its weights.
    pub(super) fn decode(&self, row: &[u8]) -> Vec<f32> {
        match self.typ {
            gguf::Q8_0 => cpu::q8_row(row),
            gguf::IQ4_NL => cpu::iq4nl_row(row),
            gguf::Q5_1 => cpu::q5_1_row(row),
            _ => cpu::q4_row(row),
        }
    }
}

/// Rows of the buffers a batch reads back and the output's inputs: per position, what the CPU
/// needs of a layer, and what the output mixer needs of the last.
pub(super) struct Rows {
    pub(super) picked_staging: Buffer, // [position][3 used]
    pub(super) x_staging: Buffer,      // [position][d]: h′
    pub(super) guess: Buffer,          // [position][experts + 1]: the next layer's router on h′
    pub(super) guess_staging: Buffer,
    pub(super) record_staging: Buffer, // [layer][RECORDED][d]: h
    /// The output's inputs, a position's rows of x, f_sh, the router's outputs, the two experts'
    /// sums and w′, copied from the run's buffers: (from, to, bytes of a position).
    pub(super) last: Vec<(Buffer, Buffer, u64)>,
}

impl Qwen4 {
    /// The tokens' embeddings (section 4.1), [token][d], a picture's rows where one stands
    /// (`pictured`), and the reads of their n-gram rows E
    /// (section 8) started, for `rows_take`; and the n-gram context moved on by the tokens. The
    /// embeddings are in RAM never waiting; otherwise they are read here and waited for. Every
    /// row is read at once, ROW_READS at a time (`RowReads`; one after another, the 17 of a token
    /// took some 1.2 ms, and never waiting, behind the experts on their way, 1.6 to 2.9). The
    /// n-gram layer is the model's second: a step asks here and takes the rows only where its
    /// first layer's CPU part ends (`cpu_part`), so they are read while that layer runs.
    pub(super) fn rows_ask(&mut self, tokens: &[u32]) -> io::Result<Vec<f32>> {
        let (d, ng) = (self.d, &self.ngram);
        let (len, ngram_len) = (self.embed_len(), ng.row_bytes());
        if let Some(token) = tokens.iter().find(|&&t| t as usize >= self.vocab) {
            panic!("token {token} is not in the vocabulary");
        }
        let mut embeddings = Vec::with_capacity(tokens.len() * d);
        // With KEYHOLE_TABLE=1 the table is in RAM in exact mode too, read once here: a run's rows are then
        // not read from the drive and waited for before its first layer (some 150 us a pass of Qwen4-35B-A3B,
        // whose embedding is 515 MB). The same bytes either way.
        if self.table.is_empty() && std::env::var_os("KEYHOLE_TABLE").is_some_and(|v| v == "1") {
            self.table = self.embed_table()?;
        }
        if self.table.is_empty() {
            self.row_reads.start(&tokens.iter().map(|&t| (self.embedding + t as u64 * len as u64, len)).collect::<Vec<_>>());
            self.row_reads.finish()?.chunks_exact(len).for_each(|row| embeddings.extend(self.embed_row(row)));
        } else {
            tokens.iter().for_each(|&t| embeddings.extend(self.embed_row(&self.table[t as usize * len..][..len])));
        }
        let mut reads: Vec<(u64, usize)> = vec![]; // (where in the file, bytes)
        for &token in tokens {
            // The context: what is before position 0 reads as the reset token, and a reset token
            // cuts what is before it; the token's own does not.
            let c1 = self.before[0].unwrap_or(ng.reset);
            let c2 = if c1 == ng.reset { ng.reset } else { self.before[1].unwrap_or(ng.reset) };
            let m = &ng.multipliers;
            let h2 = (token as u64).wrapping_mul(m[0]) ^ (c1 as u64).wrapping_mul(m[1]);
            let h3 = h2 ^ (c2 as u64).wrapping_mul(m[2]);
            for head in 0..2 * ng.per {
                let hash = if head < ng.per { h2 } else { h3 };
                reads.push((ng.table + (hash % ng.sizes[head] + ng.offsets[head]) * ngram_len as u64, ngram_len));
            }
            self.before = [Some(token), self.before[0]];
        }
        self.ngram_reader().start(&reads);
        self.pictured(tokens, &mut embeddings)?; // a picture's places read its rows
        Ok(embeddings)
    }

    /// The whole embedding table as the file stores it, read from the file.
    pub(super) fn embed_table(&self) -> io::Result<Vec<u8>> {
        let mut table = vec![0; self.vocab * self.embed_len()];
        for (i, part) in table.chunks_mut(1 << 26).enumerate() {
            self.store.read(self.embedding + (i << 26) as u64, part)?;
        }
        Ok(table)
    }

    /// Bytes of a row of the embedding table as the file stores it: Q8_0, or in unsloth's files a
    /// K-quant or IQ4_NL (docs/quants.md).
    pub(super) fn embed_len(&self) -> usize {
        match crate::kquants::Kq::of(self.embed_typ) {
            Some(kq) => kq.row_bytes(self.d),
            None => self.d / 32 * if self.embed_typ == gguf::IQ4_NL { 18 } else { 34 },
        }
    }

    /// A row of the embedding table, `embed_len` bytes as stored, to its weights: each ggml's f32
    /// value (kquants.rs, cpu.rs).
    pub(super) fn embed_row(&self, row: &[u8]) -> Vec<f32> {
        match crate::kquants::Kq::of(self.embed_typ) {
            Some(kq) => {
                let mut weights = vec![0f32; self.d];
                kq.dequantize(row, &mut weights);
                weights
            }
            None if self.embed_typ == gguf::IQ4_NL => cpu::iq4nl_row(row),
            None => cpu::q8_row(row),
        }
    }

    /// The n-gram rows E that `rows_ask` asked for, [token][d], once they are all read.
    pub(super) fn rows_take(&self) -> io::Result<Vec<f32>> {
        Ok(self.ngram_reader().finish()?.chunks_exact(self.ngram.row_bytes()).flat_map(|row| self.ngram.decode(row)).collect())
    }

    /// The readers of the n-gram rows: those of the embedding, where the table is in its file.
    pub(super) fn ngram_reader(&self) -> &RowReads {
        self.ngram_reads.as_ref().unwrap_or(&self.row_reads)
    }
}
