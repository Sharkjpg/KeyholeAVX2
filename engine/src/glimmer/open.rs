//! The load: what the file is, the sizes, the buffers and kernels, then the weights, a piece of a matrix at a time: read past the system's cache,
//! laid out anew on all of the processor's threads (`slabs::lay_slab`), written into the card's memory.

use super::head::{self, Head, Pairs};
use super::plan::{Buf, Inputs, Kernels, PIECE as PIECE_, Sizes, Slice, Tables};
use super::shape::{ALIGN, Matrix, Norm, Shape};
use super::{Drafter, Exec, Glimmer, LENGTHS, LONG, READ, READ_BYTES, card::Card, long, twin::Twin};
use crate::gguf::{self, BF16, Gguf, Q8_0, Tensor};
use crate::glimmer_kernels::attention::{BLOCK, HEAD, Turns, filled, safe};
use crate::gpu::Gpu;
use crate::nemo::embed::{Embedding, Pages};
use crate::nemo_kernels::products::Weights;
use crate::server::park::{available, set_aside};
use crate::slabs;
use std::collections::HashMap;
use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::mpsc::sync_channel;
use std::sync::{Arc, Mutex};

pub struct Opening {
    /// The positions of the context.
    pub ctx: usize,
    /// Those of them that the card holds (`Sizes::held`); None: all, or as many as it has room for, and RAM the others.
    pub held: Option<usize>,
    /// The blocks whose matrices lie in RAM (`Sizes::aside`); None: as many as the card has no room for.
    pub aside: Option<usize>,
    /// The bytes of VRAM that the load may take; None: what is free.
    pub room: Option<u64>,
    /// Long prompts are read faster and not exactly (`Glimmer::rounds`).
    pub rounds: bool,
    /// Replies are written so too, where the card's matrix units do what that takes (`Glimmer::writes_short`); None: as KEYHOLE_WRITE16 says, or else like the prompts.
    pub writes: Option<bool>,
    /// Bytes of it that the load leaves for what is made later: the pictures' encoder.
    pub left: usize,
    /// The pass on the processor, by the kernels' twins.
    pub twin: bool,
    /// The draft model's file.
    pub head: Option<PathBuf>,
}

/// Bytes of the file read at a time.
const PIECE: usize = 32 << 20;
/// Bytes of VRAM that a load leaves beside its buffers, for the driver's own.
const SPARE: usize = 300_000_000;
/// A load that would leave less than this of what is counted as free asks the card first whether it gives as much.
const DOUBTED: u64 = 1_500_000_000;
/// And where the card holds a part of a long context: so much for other programs too, as a load of the other models leaves. It costs some 22,000 positions of the part.
const ROOMY: usize = 600_000_000;

/// The one or the other, or what KEYHOLE_SPARE_GB says, but for what the driver needs.
fn spared(roomy: bool) -> usize {
    crate::gpu::spare_asked().map_or(if roomy { ROOMY } else { SPARE }, |asked| SPARE.max(asked as usize))
}
/// The RAM that a load beside an integrated GPU leaves to the system and other programs, as NemoChonk-Nano's does.
const LEFT: u64 = 2_000_000_000;
/// The positions of a longer context that the card holds before any of the model goes to RAM.
const LEAST: usize = 4 * PIECE_;

#[derive(Default)]
struct Files {
    open: HashMap<PathBuf, File>,
    pages: Pages,
}

impl Files {
    fn read(&mut self, t: &Tensor, at: usize, bytes: usize) -> io::Result<&[u8]> {
        if !self.open.contains_key(&t.file) {
            self.open.insert(t.file.clone(), crate::store::open_unbuffered(&t.file)?);
        }
        self.pages.read(&self.open[&t.file], t.offset + at as u64, bytes)
    }

    fn floats(&mut self, t: &Tensor) -> io::Result<Vec<f32>> {
        Ok(gguf::f32s(self.read(t, 0, t.bytes())?))
    }

    /// Rows of a matrix as packing `w` has them: the file's bytes, or one of 16 bits or more rounded to 8 (`shape::packing`, `Head::of`).
    fn rows(&mut self, t: &Tensor, w: Weights, first: usize, rows: usize) -> io::Result<Vec<u8>> {
        let row = t.bytes() / t.dims[1] as usize;
        let stored = self.read(t, first * row, rows * row)?;
        Ok(if w == Weights::Q8 && t.typ != Q8_0 { gguf::rows_to_q8_0(t, rows, stored) } else { stored.to_vec() })
    }

    /// A small matrix into its place, its rows in the kernels' order for the turning (`head::side_by_side`).
    fn turned(&mut self, exec: &mut dyn Exec, t: &Tensor, w: Weights, to: Slice) -> io::Result<()> {
        let (cols, row) = (t.dims[0] as usize, slabs::file_row(w, t.dims[0] as usize));
        let stored = self.rows(t, w, 0, t.dims[1] as usize)?;
        let mut moved = vec![0u8; stored.len()];
        stored.chunks_exact(row).enumerate().for_each(|(i, from)| moved[head::side_by_side(i) * row..][..row].copy_from_slice(from));
        let laid: Vec<u8> = slabs::lay(w, t.dims[1] as usize, cols, &moved).iter().flat_map(|w| w.to_le_bytes()).collect();
        exec.write(to, &laid);
        Ok(())
    }
}

/// Matrices from the files into their places, a piece after the other: the next ones are read while one is laid out for the kernels, and it is laid out
/// while those before it go to the card.
fn matrices(exec: &mut dyn Exec, list: &[(&Tensor, Weights, Slice)]) -> io::Result<()> {
    // Of each piece: its matrix, its first slab and its rows.
    let pieces: Vec<(usize, usize, usize)> = list
        .iter()
        .enumerate()
        .flat_map(|(i, (t, w, _))| {
            let (rows, some) = (t.dims[1] as usize, (PIECE / (slabs::file_row(*w, t.dims[0] as usize) * slabs::ROWS)).max(1));
            (0..rows.div_ceil(slabs::ROWS)).step_by(some).map(move |first| (i, first, (some * slabs::ROWS).min(rows - first * slabs::ROWS)))
        })
        .collect();
    let (pieces, (read, stored), (lay, laid)) = (&pieces, sync_channel::<io::Result<Vec<u8>>>(2), sync_channel::<io::Result<Vec<u32>>>(2));
    std::thread::scope(|scope| {
        scope.spawn(move || {
            let mut files = Files::default();
            for &(i, first, rows) in pieces {
                let (t, w, _) = list[i];
                if read.send(files.rows(t, w, first * slabs::ROWS, rows)).is_err() {
                    return; // what was read before could not be used
                }
            }
        });
        scope.spawn(move || {
            for (&(i, _, _), stored) in pieces.iter().zip(stored) {
                let (t, w, _) = list[i];
                let (cols, row, slab) = (t.dims[0] as usize, slabs::file_row(w, t.dims[0] as usize), slabs::slab_bytes(w, t.dims[0] as usize));
                let laid = stored.map(|stored| {
                    let mut laid = vec![0u32; stored.len().div_ceil(slabs::ROWS * row) * slab / 4];
                    let tasks: Vec<_> = stored.chunks(slabs::ROWS * row).zip(laid.chunks_exact_mut(slab / 4)).map(Mutex::new).collect();
                    crate::cpu::run(tasks.len(), &|i| {
                        let (from, to) = &mut *tasks[i].lock().unwrap();
                        slabs::lay_slab(w, cols, from, to);
                    });
                    drop(tasks);
                    laid
                });
                if lay.send(laid).is_err() {
                    return;
                }
            }
        });
        for (&(i, first, _), laid) in pieces.iter().zip(laid) {
            let ((t, w, to), laid) = (list[i], laid?);
            // Safety: words as bytes.
            let bytes = unsafe { std::slice::from_raw_parts(laid.as_ptr() as *const u8, 4 * laid.len()) };
            exec.write(Slice { buf: to.buf, at: to.at + first * slabs::slab_bytes(w, t.dims[0] as usize), bytes: bytes.len() }, bytes);
        }
        Ok(())
    })
}

fn invalid(e: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, e.into())
}

/// Loads the model whose header is `g`.
pub fn open(model: &Path, g: &Gguf, how: Opening) -> io::Result<Glimmer> {
    let shape = Shape::of(g).map_err(|e| invalid(format!("{}: {e}", model.display())))?;
    let rows = READ;
    let ctx = filled(how.ctx.clamp(1, shape.longest));
    // Room for the longest run behind the window; and no context goes back by a piece or more, for the card may hold no more of the blocks without one (`Sizes::held`).
    let ring = (4 * shape.window).clamp(shape.window + LONG, shape.window + PIECE_ - BLOCK).next_multiple_of(BLOCK);
    let mut sizes = Sizes { ctx, held: ctx, aside: 0, ring, rows, ends: *LENGTHS.last().unwrap(), long: 0, own: false };
    let tensor = |name: &str| &g.tensors[name];
    let mut head = match &how.head {
        None => None,
        Some(path) => {
            let g = crate::sources::read_model(path)?;
            let head = Head::of(&g, &shape).map_err(|e| invalid(format!("{}: {e}", path.display())))?;
            Some((head, g))
        }
    };
    let tables = Tables::of(shape.packings().chain(head.iter().flat_map(|(h, _)| h.packings())));
    let mut files = Files::default();
    for b in 0..shape.blocks.len() {
        if !safe(&files.floats(tensor(&Norm::Q.name(b)))?, &files.floats(tensor(&Norm::K.name(b)))?) {
            return Err(invalid(format!("{}: the norms of block {b}'s queries and keys make scores that the sums of the attention are not made for", model.display())));
        }
    }
    let gpu = if how.twin { None } else { Some(Gpu::new().map_err(io::Error::other)?) };
    if let Some(gpu) = &gpu {
        slabs::singles::ask(gpu); // whether the card multiplies four bytes at once, for the products' kernels
    }
    // KEYHOLE_READ16_UNITS=0: not on the matrix units, as on a card that has none.
    if let Some(gpu) = gpu.as_ref().filter(|gpu| how.rounds && shape.on_units() && crate::mma::rounded::fits(gpu) && std::env::var_os("KEYHOLE_READ16_UNITS").is_none_or(|v| v != "0")) {
        sizes.long = long(gpu.compute_units(), shape.kv);
    }
    // The other runs too, where a draft model makes them long enough: one of a row or two takes longer so.
    let writes = how.writes.unwrap_or_else(|| std::env::var("KEYHOLE_WRITE16").map_or(how.rounds, |v| v == "1"));
    if let Some((h, _)) = head.as_mut().filter(|_| writes && gpu.as_ref().is_some_and(slabs::own::fits)) {
        let mut matrices = Matrix::ALL.into_iter().map(|m| shape.size(m)).chain(head::Matrix::OF_A_BLOCK.into_iter().chain(head::Matrix::ENDS).map(|m| h.size(m)));
        let cut = matrices.all(|(rows, cols)| slabs::own::cuts(rows, cols));
        h.own = cut && shape.on_units() && shape.packings().chain(h.packings()).all(slabs::units::takes);
        sizes.own = h.own;
    }
    // The rows of a prompt's longest run, the better one first: in 8 bits as many as read fastest, where the card has the 300 MB more that they take.
    let reads: &[usize] = if how.rounds && sizes.long == 0 && !sizes.own { &[READ_BYTES, READ] } else { &[READ] };
    let head_ = head.as_ref().map(|(h, _)| h);
    let sized = |rows: usize, held: usize, aside: usize| Sizes { rows, held: held.min(ctx), aside, ..sizes };
    let room = |sizes: &Sizes, ram: bool| shape.buffers(sizes, &tables, head_).iter().filter(|b| shape.in_ram(sizes, b.0) == ram).map(|b| b.1).sum::<usize>();
    sizes = match how.room.or_else(|| gpu.as_ref().and_then(Gpu::vram_unheld)) {
        Some(free) if how.held.is_none() || how.aside.is_none() => {
            // As much of the context as fits; where that is less than `LEAST` positions, a prompt goes in shorter runs, and only then blocks go to RAM: a chat
            // that is short pays for these alone, and with every reply.
            let pieces = |most: usize| (1..most.div_ceil(PIECE_)).rev().map(|n| n * PIECE_).filter(|&n| n >= 2 * PIECE_);
            let helds: Vec<usize> = how.held.map_or_else(|| [ctx].into_iter().chain(pieces(ctx)).filter(|&held| held >= LEAST.min(ctx)).collect(), |held| vec![held.next_multiple_of(PIECE_).max(2 * PIECE_)]);
            let asides = how.aside.map_or(0..=shape.blocks.len(), |n| n..=n);
            let fitting = |free: u64| {
                asides
                    .clone()
                    .flat_map(|aside| reads.iter().map(move |&rows| (rows, aside)))
                    .flat_map(|(rows, aside)| helds.iter().map(move |&held| (rows, held, aside)))
                    .map(|(rows, held, aside)| sized(rows, held, aside))
                    .find(|s| room(s, false) + how.left + spared(s.aside == 0 && s.held > LEAST) <= free as usize)
                    .ok_or_else(|| io::Error::other(format!("the graphics card has {:.1} GB free: too little for this model, even with its matrices in RAM", free as f64 / 1e9)))
            };
            let fits = fitting(free)?;
            // What is free may be less than every count says: on an RX 7900 GRE beside 0.6 GB of other programs' 16.1 GB were free, and at 15.6 it gave no more.
            // So where little would be left, as much is made first and given back at once, and where the card refuses some of it, what it gave is all there is.
            let all = (room(&fits, false) + how.left) as u64;
            match gpu.as_ref().filter(|_| how.room.is_none() && all + DOUBTED > free).map(|gpu| gpu.vram_holding(all + SPARE as u64, 0, 16 << 20)) {
                Some(Err(Some((_, _, left)))) => fitting(all + SPARE as u64 - left)?,
                _ => fits,
            }
        }
        _ => sized(reads[0], how.held.map_or(ctx, |held| held.next_multiple_of(PIECE_).max(2 * PIECE_)), how.aside.unwrap_or(0)),
    };
    // An integrated GPU's memory is the PC's RAM: both parts come out of what is free of it, and of what the BIOS set aside.
    if let Some(free) = gpu.as_ref().filter(|gpu| gpu.integrated).and_then(|_| available()) {
        let (all, has) = (|sizes: &Sizes| (room(sizes, false) + room(sizes, true) + how.left) as u64, set_aside() + free.saturating_sub(LEFT));
        if all(&sizes) > has {
            sizes.rows = READ;
        }
        let all = all(&sizes);
        if all > has {
            let [all, has] = [all, has].map(|bytes| bytes as f64 / 1e9);
            return Err(io::Error::other(format!("this GPU's memory is the PC's RAM, of which it can have {has:.1} GB: the model and its context take {all:.1}. A shorter context or a smaller file takes less, and closing other programs gives more")));
        }
    }
    let aside = room(&sizes, true);
    if aside > 0 && gpu.as_ref().and_then(Gpu::importer).is_some_and(|ram| !ram.host_room(aside as u64)) {
        return Err(io::Error::other(format!("{:.1} GB of this model and its context lie in RAM, and the PC has no room for them", aside as f64 / 1e9)));
    }
    let buffers = shape.buffers(&sizes, &tables, head_);
    let mut exec: Box<dyn Exec> = match gpu {
        None => Box::new(Twin::new(&buffers)),
        Some(gpu) => Box::new(Card::new(gpu, &buffers, |buf| shape.in_ram(&sizes, buf))),
    };
    for b in 0..shape.blocks.len() {
        for n in Norm::ALL {
            exec.write(shape.norm(b, n), super::bytes(&files.floats(tensor(&n.name(b)))?));
        }
    }
    let kernels = Kernels::of(&shape, &sizes, &tables, head_, &[&LENGTHS[..], &[READ], if sizes.rows > READ { &[READ_BYTES] } else { &[] }].concat(), if sizes.own { Inputs::Own } else if how.rounds { Inputs::Bytes } else { Inputs::Whole });
    exec.make(kernels.all().cloned().collect());
    let output = (tensor("output.weight"), shape.output, Slice { buf: Buf::Output, at: 0, bytes: shape.output_bytes() });
    let every = shape.blocks.iter().enumerate().flat_map(|(b, block)| Matrix::ALL.map(|m| (tensor(&m.name(b)), block.packing(m), shape.matrix(b, m))));
    matrices(&mut *exec, &every.chain([output]).collect::<Vec<_>>())?;
    exec.write(shape.norm(shape.blocks.len(), Norm::Attention), super::bytes(&files.floats(tensor("output_norm.weight"))?));
    let words = |v: &[u32]| v.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
    for (_, to, table) in &tables.0 {
        exec.write(*to, &words(table));
    }
    for (i, piece) in shape.pieces(&sizes).iter().enumerate() {
        exec.write(Slice { buf: Buf::Pieces, at: i * ALIGN, bytes: 16 }, &words(&piece.words()));
    }
    let norm = files.floats(tensor(&Norm::Attention.name(0)))?;
    let (mut embed, turns) = (Embedding::open(tensor("token_embd.weight"))?, Turns::new(shape.base));
    embed.hold(6 << 30);
    let patch = g.tokens.iter().position(|t| t == super::picture::PATCH).map(|at| at as u32);
    let drafter = match head {
        None => None,
        Some((head, g)) => Some(drafter(&mut *exec, &mut files, head, &g, &mut embed)?),
    };
    Ok(Glimmer { shape: Arc::new(shape), sizes, exec: std::mem::ManuallyDrop::new(exec), kernels, tables, plans: HashMap::new(), drafter, embed, handed: Default::default(), pictures: vec![], patch, turns, norm, pos: 0, most: 0, from: 0, back: None, wrote: vec![], weighs: None, reach: None, pace: super::pace::Pace::new(sizes.own), rounds: how.rounds })
}

/// The draft model's weights into their places.
fn drafter(exec: &mut dyn Exec, files: &mut Files, head: Head, g: &Gguf, embed: &mut Embedding) -> io::Result<Drafter> {
    let tensor = |name: &str| &g.tensors[name];
    let every = (0..head.blocks.len()).flat_map(|b| head::Matrix::OF_A_BLOCK.map(|m| (b, m))).chain(head::Matrix::ENDS.map(|m| (0, m)));
    let (turned, plain): (Vec<_>, Vec<_>) = every.partition(|(_, m)| m.turned());
    for (b, m) in turned {
        let (w, to) = head.matrix(b, m);
        files.turned(exec, tensor(&m.name(b)), w, to)?;
    }
    let plain = plain.into_iter().map(|(b, m)| {
        let (w, to) = head.matrix(b, m);
        (tensor(&m.name(b)), w, to)
    });
    matrices(exec, &plain.collect::<Vec<_>>())?;
    for b in 0..head.blocks.len() {
        for n in head::Norm::ALL {
            let mut v = files.floats(tensor(&n.name(b)))?;
            if n.turned() {
                let old = v.clone();
                (0..HEAD).for_each(|i| v[head::side_by_side(i)] = old[i]);
            }
            exec.write(head.norm(b, n), super::bytes(&v));
        }
    }
    for (i, name) in head::ENDS.iter().enumerate() {
        exec.write(head.end(i), super::bytes(&files.floats(tensor(name))?));
    }
    let mut masks = vec![0u8; 4 * head.width * head.rows];
    embed.rows(&vec![head.mask; head.rows], &mut masks)?;
    exec.write(Slice { buf: Buf::Noise, at: 0, bytes: masks.len() }, &masks);
    let mut table = |name: &str| -> io::Result<Vec<u8>> {
        let t = tensor(name);
        let stored = files.read(t, 0, t.bytes())?;
        Ok(if t.typ == BF16 { stored.to_vec() } else { gguf::remade(t.typ, BF16, t.dims[0] as usize, stored) })
    };
    let pairs = Pairs { before: table(head::PAIRS[0])?, after: table(head::PAIRS[1])?, rank: head.rank, sums: head.sums(head::Matrix::Gate) };
    Ok(Drafter { turns: Turns::new(head.base), pairs, head, waiting: (0, 0) })
}
