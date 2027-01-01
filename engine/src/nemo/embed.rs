//! The embedding's rows, read from the drive as tokens need them: whole, the table would take the RAM of 255 experts. The
//! rows read last stay in RAM, as the file stores them. And `Pages`, by which the load reads the file too.

use crate::gguf::{self, BF16};
use std::collections::HashMap;
use std::fs::File;
use std::io;
#[cfg(windows)]
use std::os::windows::fs::FileExt;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};
#[cfg(target_os = "linux")]
use crate::store::SeekReadExt as _;

const PAGE: usize = 4096;

/// A page of the file, aligned as reads past the system's cache need.
#[derive(Clone)]
#[repr(C, align(4096))]
struct Page([u8; PAGE]);

/// Memory for reads past the system's cache, which would otherwise keep a copy of what goes into VRAM or RAM anyway, and slow
/// the experts' reads for as long as a file is open that was read through it (store.rs).
#[derive(Default)]
pub(crate) struct Pages(Vec<Page>);

impl Pages {
    /// `bytes` bytes of the file, which `store::open_unbuffered` opened, from byte `at` on.
    pub(crate) fn read(&mut self, file: &File, at: u64, bytes: usize) -> io::Result<&[u8]> {
        let skew = (at % PAGE as u64) as usize;
        let pages = (skew + bytes).div_ceil(PAGE);
        if self.0.len() < pages {
            self.0.resize(pages, Page([0; PAGE]));
        }
        // Safety: the pages are one allocation of plain bytes, borrowed alone.
        let all = unsafe { std::slice::from_raw_parts_mut(self.0.as_mut_ptr() as *mut u8, pages * PAGE) };
        let got = file.seek_read(all, at - skew as u64)?;
        if got < skew + bytes {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, format!("the file ends {} bytes into the {bytes} at {at}", got.saturating_sub(skew))));
        }
        Ok(&all[skew..][..bytes])
    }
}

/// Rows kept in RAM: 53 MB of the real model's.
const KEPT: usize = 16_384;
/// Rows read at once, each on a handle of its own: Windows makes the reads of one handle wait for each other.
const READERS: usize = 16;
/// Rows that a thread makes f32 of at a time.
const AT_ONCE: usize = 32;

struct Reader {
    file: File,
    pages: Pages,
    /// The rows it read last, one behind another, or why it could not.
    got: io::Result<Vec<u8>>,
}

pub(crate) struct Embedding {
    readers: Vec<Mutex<Reader>>,
    file: PathBuf,
    /// All of the table, from when a thread has read it (`hold`).
    whole: Arc<OnceLock<Vec<u8>>>,
    /// Where in the file the table begins, its rows, and a row's bytes there.
    at: u64,
    count: usize,
    row: usize,
    /// Whether they are in BF16, not in Q8_0.
    halves: bool,
    /// The rows kept: a token's place; each place's token, whether it was used since the hand last passed it, its bytes.
    place: HashMap<u32, usize>,
    token: Vec<u32>,
    used: Vec<bool>,
    rows: Vec<u8>,
    hand: usize,
    kept: usize,
}

impl Embedding {
    /// Of a table in Q8_0 or BF16.
    pub(crate) fn open(table: &gguf::Tensor) -> io::Result<Embedding> {
        let reader = || -> io::Result<_> { Ok(Mutex::new(Reader { file: crate::store::open_unbuffered(&table.file)?, pages: Pages::default(), got: Ok(vec![]) })) };
        let count = table.dims[1] as usize;
        Ok(Embedding { readers: (0..READERS).map(|_| reader()).collect::<io::Result<_>>()?, file: table.file.clone(), whole: Default::default(), at: table.offset, count, row: table.bytes() / count, halves: table.typ == BF16, place: HashMap::new(), token: vec![], used: vec![], rows: vec![], hand: 0, kept: KEPT })
    }

    /// Has a thread of its own read the whole table into RAM, if the PC has room for it and `spare` bytes more. From then on a row is there at once: a drive
    /// that is asked for one now and then takes half a millisecond, for it dozes off in between. Where that fails the rows are read as before.
    pub(crate) fn hold(&self, spare: u64) {
        let (bytes, at, file, whole) = (self.count * self.row, self.at, self.file.clone(), self.whole.clone());
        if crate::server::park::available().is_none_or(|free| free < bytes as u64 + spare) {
            return;
        }
        std::thread::spawn(move || {
            const AT_ONCE: usize = 16 << 20;
            let (Ok(file), mut pages, mut all) = (crate::store::open_unbuffered(&file), Pages::default(), Vec::with_capacity(bytes)) else { return };
            while all.len() < bytes {
                let Ok(some) = pages.read(&file, at + all.len() as u64, AT_ONCE.min(bytes - all.len())) else { return };
                all.extend_from_slice(some);
            }
            let _ = whole.set(all);
        });
    }

    /// The tokens' rows as the file stores them, for `row_of`, where the whole table is in RAM.
    pub(crate) fn at_hand(&self, tokens: &[u32]) -> Option<Vec<&[u8]>> {
        let all = self.whole.get()?;
        assert!(tokens.iter().all(|&t| (t as usize) < self.count), "a token of the vocabulary");
        Some(tokens.iter().map(|&t| &all[t as usize * self.row..][..self.row]).collect())
    }

    /// One of them as f32.
    pub(crate) fn row_of(&self, stored: &[u8], out: &mut [f32]) {
        if self.halves {
            crate::nemo_kernels::fast(|| stored.chunks_exact(2).zip(out.iter_mut()).for_each(|(half, out)| *out = f32::from_bits((u16::from_le_bytes([half[0], half[1]]) as u32) << 16)));
        } else {
            out.copy_from_slice(&crate::cpu::q8_row(stored));
        }
    }

    /// The tokens' rows as f32, one behind another, into `out`. An error leaves what is kept as it was.
    pub(crate) fn rows(&mut self, tokens: &[u32], out: &mut [u8]) -> io::Result<()> {
        assert!(tokens.iter().all(|&t| (t as usize) < self.count), "a token of the vocabulary");
        if let Some(all) = self.whole.get() {
            let stored = tokens.iter().map(|&t| &all[t as usize * self.row..][..self.row]).collect();
            floats(self.row, self.halves, stored, out);
            return Ok(());
        }
        let mut fresh: Vec<u32> = tokens.iter().copied().filter(|t| !self.place.contains_key(t)).collect();
        fresh.sort_unstable();
        fresh.dedup();
        let (at, row, some) = (self.at, self.row, &fresh);
        crate::cpu::run(READERS.min(some.len()), &|r| {
            let Reader { file, pages, got } = &mut *self.readers[r].lock().unwrap();
            *got = some.iter().skip(r).step_by(READERS).try_fold(vec![], |mut all, &t| {
                all.extend_from_slice(pages.read(file, at + t as u64 * row as u64, row)?);
                Ok(all)
            });
        });
        let mut read = vec![];
        for reader in &mut self.readers[..READERS.min(fresh.len())] {
            read.push(std::mem::replace(&mut reader.get_mut().unwrap().got, Ok(vec![]))?);
        }
        let of_fresh = |i: usize| &read[i % READERS][i / READERS * row..][..row];
        let stored = tokens.iter().map(|token| match self.place.get(token) {
            Some(&place) => {
                self.used[place] = true;
                &self.rows[place * row..][..row]
            }
            None => of_fresh(fresh.binary_search(token).expect("read above")),
        });
        let stored = stored.collect();
        floats(self.row, self.halves, stored, out);
        for (i, &token) in fresh.iter().enumerate() {
            let place = self.room();
            self.place.insert(token, place);
            (self.token[place], self.used[place]) = (token, false);
            self.rows[place * row..][..row].copy_from_slice(of_fresh(i));
        }
        Ok(())
    }

    /// A place for one more row: a new one, or that of the next row not used since the hand passed it.
    fn room(&mut self) -> usize {
        if self.token.len() < self.kept {
            self.token.push(0);
            self.used.push(false);
            self.rows.resize(self.rows.len() + self.row, 0);
            return self.token.len() - 1;
        }
        loop {
            let place = self.hand;
            self.hand = (self.hand + 1) % self.kept;
            if !std::mem::take(&mut self.used[place]) {
                self.place.remove(&self.token[place]);
                return place;
            }
        }
    }
}

/// Rows of so many bytes, as the file stores them, in BF16 or in Q8_0, as f32.
fn floats(row: usize, halves: bool, stored: Vec<&[u8]>, out: &mut [u8]) {
    let one = if halves { 2 * row } else { row / 34 * 32 * 4 };
    let tasks: Vec<_> = stored.chunks(AT_ONCE).zip(out.chunks_mut(AT_ONCE * one)).map(Mutex::new).collect();
    let task = |t: usize| {
        let (stored, out) = &mut *tasks[t].lock().unwrap();
        for (stored, out) in stored.iter().zip(out.chunks_exact_mut(one)) {
            if halves {
                // A number's upper half; the lower one is zero.
                stored.chunks_exact(2).zip(out.chunks_exact_mut(4)).for_each(|(half, out)| out.copy_from_slice(&[0, 0, half[0], half[1]]));
            } else {
                out.copy_from_slice(crate::gpu::bytes(&crate::cpu::q8_row(stored)));
            }
        }
    };
    match tasks.len() {
        0 | 1 => (0..tasks.len()).for_each(task),
        some => crate::cpu::run(some, &task),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemo::tiny;
    use crate::sources::testfile::dir;

    #[test]
    fn rows_from_the_file_and_from_ram() {
        let path = dir("nemo-embed").join("small.gguf");
        tiny::write(&path, 6, 3);
        let g = gguf::read(&path).unwrap();
        let table = &g.tensors["token_embd.weight"];
        let whole = std::fs::read(&path).unwrap();
        let want = |t: u32| crate::cpu::q8_row(&whole[table.offset as usize + t as usize * 272..][..272]);
        let mut embed = Embedding::open(table).unwrap();
        embed.kept = 20;
        let mut state = 7u32;
        for turn in 0..60 {
            let tokens: Vec<u32> = (0..1 + turn % 40)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (state >> 16) % 64
                })
                .collect();
            let mut out = vec![0; tokens.len() * 1024];
            embed.rows(&tokens, &mut out).unwrap();
            for (t, row) in tokens.iter().zip(out.chunks(1024)) {
                assert_eq!(row, crate::gpu::bytes(&want(*t)), "turn {turn}, token {t}");
            }
            assert!(embed.token.len() <= 20 && embed.place.len() == embed.token.len());
            assert!(embed.place.iter().all(|(t, &p)| embed.token[p] == *t));
        }
        // A file that ends too early: said, and what is kept stays.
        let held = *embed.place.keys().next().unwrap();
        let gone = (0..64).rev().find(|t| !embed.place.contains_key(t)).unwrap();
        std::fs::write(&path, &whole[..table.offset as usize]).unwrap();
        let e = embed.rows(&[held, gone], &mut [0; 2048]).unwrap_err();
        assert_eq!(e.kind(), io::ErrorKind::UnexpectedEof);
        embed.rows(&[held, held], &mut [0; 2048]).unwrap();
    }
}
