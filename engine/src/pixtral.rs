//! The picture encoders whose weights stay on the drive: a picture in, the rows out that the text model takes at the picture's places.
//! NemoChonk-Nano's (a picture file whose projector is `pixtral`) has its own steps in `steps`, Muse Glimmer's (`muse-glimmer-1.5`) in
//! `crate::glimmer_vision`; the rest is theirs together.
//!
//! On the CPU a picture is decoded, laid on white where it is transparent, resized and cut into patches (`size`). Then a transformer's blocks over
//! the patches and a projection of each four of them to a token's row: kernels that are fixed lists of 32-bit operations (`kernels`, and the text
//! model's own products), so that a picture's rows have the same bits on every card and by the kernels' twins on the CPU.
//!
//! NemoChonk-Nano's: a picture of nx by ny tokens of 28 by 28 pixels becomes ny (nx + 1) - 1 rows: nx of a line of tokens, the file's row of a
//! break, the next line, and so on, no break behind the last. What marks the picture's end is a token of the text. 30 blocks, in which every patch
//! sees every patch.
//!
//! **The weights stay on the drive** (3.4 GB, and 2.1 of Muse Glimmer's: `file`). For each new picture they are read once, a block at a time, while
//! the card computes the block before. Kept in VRAM or RAM they would take the place of experts, and every written token would wait
//! longer for the drive; and Muse Glimmer fills the card by itself. VRAM holds one block and the working memory, 355 MB for 1,536 tokens of
//! NemoChonk-Nano's, made when the encoder is opened. Several pictures may share a pass over the file (`Vision::together`).

use crate::gpu::{self, Gpu};
use crate::nemo::record::hash;
use crate::vision::{Kind, Report, compare, decode, npy};
use encoder::Make;
use std::io;
use std::path::Path;
use std::time::Instant;

pub mod encoder;
pub mod file;
pub mod kernels;
pub mod size;
pub mod steps;
#[cfg(test)]
pub(crate) mod tiny;

pub use file::header;

/// Free RAM under which no picture is encoded: two blocks on their way to the card, the readers' pages, the pixels.
pub(crate) const LEAST_RAM: u64 = if cfg!(test) { 0 } else { 300_000_000 };

pub struct Vision {
    pub(crate) encoder: encoder::Encoder,
}

impl Vision {
    /// NemoChonk-Nano's, of the picture file at `path`, for pictures of up to `cap` tokens; all its VRAM is made here, or nothing is and the error
    /// says so. Without a card the kernels' twins compute.
    pub fn open(path: &Path, gpu: Option<&Gpu>, cap: usize) -> io::Result<Vision> {
        let (make, weights) = steps::Nemo::open(path)?;
        Vision::of(Box::new(make), weights, gpu, cap)
    }

    /// `open` of any encoder, whose file `weights` reads.
    pub fn of(make: Box<dyn Make>, weights: file::Weights, gpu: Option<&Gpu>, cap: usize) -> io::Result<Vision> {
        Ok(Vision { encoder: encoder::Encoder::open(make, weights, gpu, cap)? })
    }

    /// Numbers of a row: the text model's width.
    pub fn width(&self) -> usize {
        self.encoder.make.out()
    }

    /// Bytes of the memory that the encoder holds, in VRAM or for the twins in RAM.
    pub fn memory(&self) -> usize {
        self.encoder.memory
    }

    /// The tokens across and down of a picture of `w` by `h` pixels.
    pub fn grid(&self, w: usize, h: usize) -> [usize; 2] {
        self.encoder.make.grid(w, h, self.encoder.cap())
    }

    /// How many of these pictures, given by their tokens across and down, one pass over the file takes, from the first on.
    pub fn together(&self, grids: &[[usize; 2]]) -> usize {
        let mut tokens = 0;
        let fits = grids.iter().take_while(|[nx, ny]| {
            tokens += nx * ny;
            tokens <= self.encoder.cap()
        });
        fits.count().max(1).min(grids.len())
    }

    /// The rows of each picture, given by its tokens across and down and what `Kind::hold` kept of it, in one pass over the encoder's file: no more
    /// pictures than `together` says. An error, of a picture that cannot be read, of the file or of memory that is short, leaves the
    /// encoder ready for the next.
    pub fn encode(&mut self, gpu: Option<&Gpu>, pictures: &[([usize; 2], &[u8])]) -> io::Result<(Vec<Vec<f32>>, Report)> {
        self.encode_watched(gpu, pictures, &mut |_, _, _| {})
    }

    /// `encode`; `watch` is shown the pixels, and by the twins every step's numbers.
    pub(crate) fn encode_watched(&mut self, gpu: Option<&Gpu>, pictures: &[([usize; 2], &[u8])], watch: encoder::Watch) -> io::Result<(Vec<Vec<f32>>, Report)> {
        let wrong = |what: String| io::Error::new(io::ErrorKind::InvalidInput, what);
        let start = Instant::now();
        if let Some(free) = crate::server::park::available().filter(|&free| free < LEAST_RAM) {
            return Err(io::Error::new(io::ErrorKind::OutOfMemory, format!("the PC has {:.1} GB of RAM free, and looking at a picture takes {:.1}", free as f64 / 1e9, LEAST_RAM as f64 / 1e9)));
        }
        let (grids, cap): (Vec<[usize; 2]>, usize) = (pictures.iter().map(|p| p.0).collect(), self.encoder.cap());
        if grids.is_empty() || self.together(&grids) < grids.len() || grids.iter().any(|[nx, ny]| nx * ny == 0 || nx * ny > cap) {
            return Err(wrong(format!("pictures of {grids:?} tokens do not go through the encoder together, which takes {cap}")));
        }
        let mut given: Vec<(encoder::Room, Vec<f32>)> = vec![];
        for (grid, held) in pictures {
            for (i, (room, numbers)) in self.encoder.make.ready(*grid, held, cap, watch).map_err(wrong)?.into_iter().enumerate() {
                match given.get_mut(i) {
                    Some((_, before)) => before.extend(numbers),
                    None => given.push((room, numbers)),
                }
            }
        }
        let cpu_s = start.elapsed().as_secs_f64();
        let sizes: Vec<[usize; 2]> = grids.iter().map(|grid| grid.map(|n| n * size::MERGE)).collect();
        let (rows, took) = self.encoder.pass(gpu, &sizes, &given, watch)?;
        let mut rest = &rows[..];
        let lines = grids.iter().map(|&[nx, ny]| {
            let (own, behind) = rest.split_at(nx * ny * self.width());
            rest = behind;
            self.encoder.make.lines(own, [nx, ny])
        }).collect();
        Ok((lines, Report { cpu_s, gpu_s: took.seconds, peak_vram: gpu.and_then(|g| g.vram()).map(|v| v.1), profile: took.profile }))
    }
}

/// |a - b| / |b|.
fn apart(a: &[f32], b: &[f32]) -> f64 {
    let (d, of) = a.iter().zip(b).fold((0.0, 0.0), |(d, of), (&a, &b)| (d + (a as f64 - b as f64).powi(2), of + (b as f64).powi(2)));
    (d / of).sqrt()
}

/// How such an encoder is run alone.
pub(crate) const USAGE: &str = "engine vision MMPROJ.gguf PICTURE.. [--twin] [--max-tokens N] [--against REF.npy] [--stages DIR] [--out OUT.bin]   (of NemoChonk-Nano and of Muse Glimmer)";

/// The largest distance of the rows from a reference's (`--against`) that passes: of the tokens with content, and of all. Where a token's
/// pixels are all of one colour its row hangs on the last bits: another program in 32 bits is 9e-4 from 64 bits on a picture of
/// much blank ground, and 5e-6 on its tokens with content.
const TOLERANCE: [f64; 2] = [1e-4, 5e-3];

/// Whether each token has pixels of more than one colour: resized, those of one colour are some 1e-7 apart.
fn with_content(pixels: &[f32], [nx, ny]: [usize; 2]) -> Vec<bool> {
    let line = 3 * nx * size::UNIT;
    let of = |t: usize| {
        let corner = t / nx * size::UNIT * line + t % nx * 3 * size::UNIT;
        (0..size::UNIT).any(|y| pixels[corner + y * line..][..3 * size::UNIT].chunks_exact(3).any(|p| (0..3).any(|c| (p[c] - pixels[corner + c]).abs() > 1e-5)))
    };
    (0..nx * ny).map(of).collect()
}

/// `engine vision MMPROJ.gguf PICTURE.. [--twin] [--max-tokens N] [--against REF.npy] [--stages DIR] [--out OUT.bin]`: the pictures' rows, as
/// many pictures a pass as go together, with one hash a picture. --twin: by the kernels' twins, without a card. --against: the
/// first picture's rows, without the breaks, against a reference's; status 1 beyond `TOLERANCE`. --stages, with
/// --twin and one picture: every number inside that DIR has a NAME.npy of, against that. --out: the first picture's rows into a file:
/// nx, ny (u32 each), then the rows with the breaks as f32. `kind`: the file's.
pub(crate) fn command(args: &[String], kind: Kind) -> io::Result<()> {
    let wrong = |what: String| io::Error::new(io::ErrorKind::InvalidInput, what);
    let (mut files, mut twin, mut cap, mut flags) = (vec![], false, kind.cap(), [None, None, None]);
    let mut rest = args[1..].iter();
    while let Some(arg) = rest.next() {
        let mut value = || rest.next().ok_or_else(|| wrong(format!("{arg} needs a value after it")));
        match arg.as_str() {
            "--twin" => twin = true,
            "--max-tokens" => cap = value()?.parse().ok().filter(|&n| n > 0).ok_or_else(|| wrong("--max-tokens takes a number of tokens".into()))?,
            "--against" => flags[0] = Some(value()?),
            "--stages" => flags[1] = Some(value()?),
            "--out" => flags[2] = Some(value()?),
            flag if flag.starts_with("--") => return Err(wrong(format!("engine vision does not know {flag} for this file"))),
            file => files.push(file),
        }
    }
    if files.len() < 2 {
        return Err(wrong(format!("usage: {USAGE}")));
    }
    let [against, stages, out] = flags;
    if stages.is_some() && (!twin || files.len() != 2) {
        return Err(wrong("--stages takes --twin and one picture".into()));
    }
    let gpu = if twin { None } else { Some(Gpu::new().map_err(io::Error::other)?) };
    let used = |gpu: &Option<Gpu>| gpu.as_ref().and_then(Gpu::vram).map_or(String::new(), |v| format!("; VRAM in use {:.0} MB", v.1 as f64 / 1e6));
    let (before, start) = (used(&gpu), Instant::now());
    let mut vision = match kind {
        Kind::Muse => crate::glimmer_vision::open(Path::new(files[0]), gpu.as_ref(), cap)?,
        _ => Vision::open(Path::new(files[0]), gpu.as_ref(), cap)?,
    };
    println!("opened in {:.2} s on {}, for {} tokens: {:.0} MB{before} before{}", start.elapsed().as_secs_f64(), gpu.as_ref().map_or("the CPU", |g| &g.name), vision.encoder.cap(), vision.memory() as f64 / 1e6, used(&gpu));

    let bytes = files[1..].iter().map(|f| std::fs::read(f).map_err(|e| io::Error::new(e.kind(), format!("{f}: {e}")))).collect::<io::Result<Vec<_>>>()?;
    let mut pictures = vec![];
    for (name, bytes) in files[1..].iter().zip(&bytes) {
        let (w, h, _) = decode(bytes).map_err(|e| wrong(format!("{name}: {e}")))?;
        let (grid, held) = kind.hold(bytes, vision.encoder.cap()).ok_or_else(|| wrong(format!("{name}: the picture cannot be read")))?;
        println!("{name}: {w} x {h} to {} x {}, {} x {} tokens, {} rows", grid[0] * size::UNIT, grid[1] * size::UNIT, grid[0], grid[1], vision.encoder.make.rows(grid));
        pictures.push((grid, held));
    }
    let pictures: Vec<([usize; 2], &[u8])> = pictures.iter().map(|(grid, held)| (*grid, &held[..])).collect();
    let stage = vision.encoder.make.stages();
    let (mut first, mut b, mut good, mut seen) = (None, 0, true, vec![]);
    let mut at = 0;
    while at < pictures.len() {
        let grids: Vec<[usize; 2]> = pictures[at..].iter().map(|p| p.0).collect();
        let these = at..at + vision.together(&grids);
        let (rows, report) = vision.encode_watched(gpu.as_ref(), &pictures[these.clone()], &mut |what, binding, numbers| {
            if let (Some(dir), Some(name)) = (stages, stage(what, binding, b)) {
                if let Ok((shape, want)) = npy(&Path::new(dir).join(format!("{name}.npy"))) {
                    assert_eq!(want.len(), numbers.len(), "{name} is {shape:?} in the reference");
                    println!("  {name}: {:.2e} from the reference's", apart(numbers, &want));
                }
            }
            if what == "pixels" && seen.is_empty() {
                seen = with_content(numbers, pictures[0].0);
            }
            b += (what == "block") as usize;
        })?;
        println!("{} pictures in one pass: {:.3} s for their pixels, {:.3} s for the encoder{}", these.len(), report.cpu_s, report.gpu_s, used(&gpu));
        if !report.profile.is_empty() {
            println!("  on the card's clock, ms: {}", report.profile.iter().map(|(what, s)| format!("{what} {:.1}", s * 1e3)).collect::<Vec<_>>().join(", "));
        }
        for (name, rows) in files[1..][these.clone()].iter().zip(&rows) {
            println!("{name}: rows hash to {:016x}", hash(rows, &[]));
        }
        first = first.or(rows.into_iter().next());
        at = these.end;
    }
    let (rows, [nx, ny], width) = (first.expect("a picture"), pictures[0].0, vision.width());
    if let Some(path) = out {
        std::fs::write(path, [&(nx as u32).to_le_bytes()[..], &(ny as u32).to_le_bytes(), gpu::bytes(&rows)].concat())?;
    }
    if let Some(path) = against {
        let (shape, want) = npy(Path::new(path))?;
        let line = if rows.len() == nx * ny * width { nx } else { nx + 1 }; // with the row of its break
        let tokens: Vec<f32> = rows.chunks(line * width).flat_map(|line| &line[..nx * width]).copied().collect();
        if want.len() != tokens.len() {
            return Err(wrong(format!("{path} holds {shape:?}, and the picture has {nx} x {ny} tokens of {width}")));
        }
        let (all, median, largest, cosine) = compare(&tokens, &want, width);
        let own = |v: &[f32]| v.chunks(width).zip(&seen).filter(|(_, seen)| **seen).flat_map(|(row, _)| row).copied().collect::<Vec<f32>>();
        let content = apart(&own(&tokens), &own(&want));
        println!("against {path}: {all:.2e} in all, {content:.2e} over the {} tokens with content; a row's median {median:.2e}, largest {largest:.2e}, smallest cosine {cosine:.6}", seen.iter().filter(|&&s| s).count());
        good = content <= TOLERANCE[0] && all <= TOLERANCE[1];
    }
    if let Some(gpu) = &gpu {
        gpu.wait();
    }
    if !good {
        println!("the rows are more than {:e} from the reference's over the tokens with content, or {:e} over all", TOLERANCE[0], TOLERANCE[1]);
        std::process::exit(1);
    }
    Ok(())
}

#[cfg(test)]
mod tests;
