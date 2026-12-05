//! Pictures in a request: looked at, sized, and seen with the model's vision part (`serve --vision`; the
//! documentation of `server.rs`).

use super::request::parse;
use super::Server;
use crate::json::Json;
use crate::qwen4::Picture;
use crate::qwen4_vision::{self as vision, Vision};
use std::io;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::Instant;

/// The most tokens a picture is in the prompt unless `serve --picture-tokens` says otherwise: a larger one is
/// resized to as many (docs/qwen4-vision.md section 2; a 1920 x 1080 screenshot to 1344 x 768, 42 x 24 = 1,008
/// tokens, where llama.cpp's own cap of 4,096 leaves it 2,040). By what a picture costs here (section 10): the
/// encoder works in 0.24 MB of VRAM a token beside 0.15 GB of its own, and the experts' hot set leaves 0.5 GB
/// of VRAM free, which 1,024 tokens fit (0.40 GB) and 2,040 do not (0.64 GB); a token is then a position of the
/// prompt like any other, read at some 100 a second, and 1,024 are 3% of a context of 32,768.
pub const PICTURE_TOKENS: usize = 1024;

/// What the server sees pictures with (`Server::sees`): the model's vision part, which is read when a
/// picture comes that the server has no rows of and let go once that request's pictures are encoded (834 MB
/// of RAM and 0.15 GB of VRAM that a session's other minutes need for experts); and the rows of the last
/// request's pictures, by the hash of their bytes. A client sends the whole conversation every time, so a
/// picture is encoded once for as long as the conversation holds it. A token's row is 10 KB: 10 MB for a
/// picture at the cap.
pub(super) struct Eyes {
    pub(super) file: PathBuf,
    pub(super) cap: usize, // tokens a picture is at most
    pub(super) seen: Vec<(u64, Picture)>,
}

/// A picture of a request, looked at (`look`): the hash of its bytes, its grid of tokens (nx, ny), and its
/// pixels (width, height, RGB) if the server has no rows of it.
pub(super) struct Look {
    pub(super) hash: u64,
    pub(super) grid: [usize; 2],
    pub(super) pixels: Option<(usize, usize, Vec<u8>)>,
}

/// The member `look` writes into a picture's part of a request: its grid of tokens, [nx, ny], or [0, 0] for
/// one that could not be read. A client's own member of that name is taken out.
pub(super) const GRID: &str = "keyhole_grid";

/// The bytes of base64 text (RFC 4648, either alphabet), its padding and line breaks left out; None if
/// anything else is in it.
pub(super) fn base64(text: &str) -> Option<Vec<u8>> {
    let (mut out, mut bits, mut have) = (Vec::with_capacity(text.len() / 4 * 3), 0u32, 0);
    for c in text.bytes() {
        let six = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' | b'\n' | b'\r' => continue,
            _ => return None,
        };
        (bits, have) = (bits << 6 | six as u32, have + 6);
        if have >= 8 {
            have -= 8;
            out.push((bits >> have) as u8);
        }
    }
    Some(out)
}

/// The member `key` of an object, to change it.
pub(super) fn member<'a>(v: &'a mut Json, key: &str) -> Option<&'a mut Json> {
    match v {
        Json::Object(members) => members.iter_mut().rev().find(|(k, _)| k == key).map(|(_, v)| v),
        _ => None,
    }
}

/// The bytes a picture's part of a request holds: the Messages API's `source` of type base64, or chat
/// completions' `image_url` when it is a `data:` URL. Any other URL is not fetched: the server reads what
/// a request holds and nothing else.
fn picture_bytes(part: &Json) -> Option<Vec<u8>> {
    let source = part.get("source").filter(|s| s.get("type").and_then(Json::str) == Some("base64")).and_then(|s| s.get("data"));
    let url = part.get("image_url").map(|u| u.get("url").unwrap_or(u)).and_then(Json::str);
    match (source.and_then(Json::str), url) {
        (Some(data), _) => base64(data),
        (None, Some(url)) => base64(url.strip_prefix("data:")?.split_once(";base64,")?.1),
        _ => None,
    }
}

/// Every part of `content` (a message's, or that of a tool result among its parts) that is a picture, in the
/// order the prompt has them, to `each`.
fn pictures_in(content: &mut Json, each: &mut dyn FnMut(&mut Json)) {
    let Json::Array(parts) = content else { return };
    for part in parts {
        match part.get("type").and_then(Json::str) {
            Some("tool_result") => {
                if let Some(inner) = member(part, "content") {
                    pictures_in(inner, each);
                }
            }
            Some("image" | "image_url") => each(part),
            _ => {}
        }
    }
}

/// Looks at the pictures of a request before its prompt is rendered: writes into each picture's part of a
/// user's message or a tool's result its grid of tokens (`GRID`), from which the prompt has the picture's
/// tokens there (`content`, `qwen::render`), and returns them in the prompt's order. A picture the server
/// has rows of (`Eyes::seen`, by the hash of its bytes) is not decoded again; another is decoded from the
/// request's bytes, by Windows' decoder, and sized as the encoder will size it (`vision::target_size`, at
/// most `Eyes::cap` tokens). One that cannot be read (not base64, no format Windows decodes, a strip so
/// long that the size rule's smallest side takes it past the cap) gets the grid [0, 0] and is a line of
/// text, as every picture is without `eyes`: a request is not refused for what a tool returned.
pub(super) fn look(eyes: Option<&Eyes>, body: &mut Json) -> Vec<Look> {
    let mut looks = vec![];
    let Some(Json::Array(messages)) = member(body, "messages") else { return looks };
    for m in messages {
        let sees = eyes.filter(|_| matches!(m.get("role").and_then(Json::str), Some("user" | "tool")));
        let Some(content) = member(m, "content") else { continue };
        pictures_in(content, &mut |part| {
            let read = sees.and_then(|eyes| {
                let bytes = picture_bytes(part)?;
                let hash = bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3)); // FNV-1a
                if let Some((_, p)) = eyes.seen.iter().find(|(h, _)| *h == hash) {
                    return Some(Look { hash, grid: [p.nx, p.ny], pixels: None });
                }
                let (w, h, rgb) = vision::decode(&bytes).ok()?;
                let (w2, h2) = vision::target_size(w, h, vision::MIN_TOKENS, eyes.cap);
                (w2 / 32 * (h2 / 32) <= eyes.cap).then(|| Look { hash, grid: [w2 / 32, h2 / 32], pixels: Some((w, h, rgb)) })
            });
            let Json::Object(members) = part else { return };
            members.retain(|(k, _)| k != GRID);
            if sees.is_some() {
                let [nx, ny] = read.as_ref().map_or([0, 0], |l| l.grid);
                members.push((GRID.into(), Json::Array(vec![nx.into(), ny.into()])));
            }
            looks.extend(read);
        });
    }
    looks
}

/// Where each picture of a request stands in its prompt: the places of the runs of the picture's token
/// (`pad`), which nothing but a picture puts there, one run a picture in order, each as long as its grid.
/// Anything else is refused: a prompt whose pictures are not the request's is not run.
pub(super) fn places(prompt: &[u32], pad: u32, looks: &[Look]) -> Result<Vec<usize>, String> {
    let starts: Vec<usize> = (0..prompt.len()).filter(|&i| prompt[i] == pad && (i == 0 || prompt[i - 1] != pad)).collect();
    let fit = |(&at, l): (&usize, &Look)| prompt[at..].iter().take_while(|&&t| t == pad).count() == l.grid[0] * l.grid[1];
    match starts.len() == looks.len() && starts.iter().zip(looks).all(fit) {
        true => Ok(starts),
        false => Err(format!("the prompt holds {} pictures and the request {}, or not of the same sizes", starts.len(), looks.len())),
    }
}

/// How many of a prompt's first tokens the context holds, of the `same` its tokens say: every picture of a
/// grid is the same tokens, so a picture of the prompt (place, hash) that the context holds another of, or
/// none, at its place (`held`) is where the prompt leaves the context.
pub(super) fn until(same: usize, pictures: &[(usize, u64)], held: &[(usize, u64)]) -> usize {
    pictures.iter().filter(|p| !held.contains(p)).map(|p| p.0).fold(same, usize::min)
}

impl Server {
    /// From now on the model sees the pictures of a request (`serve --vision FILE`): `file` is its vision
    /// part (the projector file), and a picture is `cap` tokens at most. Nothing of the file is read until
    /// a picture comes but its header, here, so that another file fails at the start.
    pub fn sees(&mut self, file: &Path, cap: usize) -> io::Result<()> {
        let m = &self.m;
        // Rows as wide as the model's: a vision part of another model (Flash-Next's are 2560 wide, Qwen4-35B-A3B's 2048) is refused here.
        let width = vision::width(&vision::header(file)?);
        if width != m.d {
            return Err(io::Error::other(format!("{}: its rows are {width} wide and the model's are {}: the vision part of another model", file.display(), m.d)));
        }
        assert!(self.tok.special("<|image_pad|>") == m.image_token, "the picture's token is not the tokenizer's <|image_pad|>");
        self.eyes = Some(Eyes { file: file.to_path_buf(), cap, seen: vec![] });
        Ok(())
    }

    /// The pictures of a request as the model takes them (`Qwen4::see`), each at its place in `prompt`, and
    /// their places and hashes. A picture the server has no rows of is encoded now: the vision part is
    /// read (834 MB of RAM), runs on the model's GPU between two of its runs, and is let go. The rows kept
    /// from then on are this request's. The log says how many pictures the prompt holds and how many of its
    /// tokens they are, and what the new ones cost: counts and seconds.
    pub(super) fn see(&mut self, id: &str, looks: Vec<Look>, prompt: &[u32]) -> Result<(Vec<Picture>, Vec<(usize, u64)>), String> {
        let (Some(eyes), m) = (&mut self.eyes, &self.m) else { return Ok(Default::default()) };
        let at = places(prompt, m.image_token, &looks)?;
        let (gpu, t0, new) = (m.gpu(), Instant::now(), looks.iter().filter(|l| l.pixels.is_some()).count());
        let (mut opened, mut peak, before) = (None, None, gpu.vram());
        let mut pictures = vec![];
        for (l, &at) in looks.iter().zip(&at) {
            let rows = match (&l.pixels, eyes.seen.iter().find(|(h, _)| *h == l.hash)) {
                (None, Some((_, p))) => p.rows.clone(),
                (Some((w, h, rgb)), _) => {
                    if opened.is_none() {
                        opened = Some((Vision::open(&eyes.file, gpu).map_err(|e| format!("the vision part could not be read: {e}"))?, t0.elapsed().as_secs_f64()));
                    }
                    let (rows, report) = opened.as_ref().unwrap().0.encode(gpu, rgb, *w, *h, eyes.cap);
                    assert!([rows.nx, rows.ny] == l.grid, "the encoder sized a picture otherwise than the prompt has it");
                    peak = peak.max(report.peak_vram);
                    Rc::new(rows.rows)
                }
                (None, None) => unreachable!("a picture looked at without pixels is one the server has rows of"),
            };
            pictures.push(Picture { at, nx: l.grid[0], ny: l.grid[1], rows });
        }
        eyes.seen = looks.iter().zip(&pictures).map(|(l, p)| (l.hash, p.clone())).collect();
        let marks: Vec<(usize, u64)> = looks.iter().zip(&at).map(|(l, &at)| (at, l.hash)).collect();
        if let Some((vision, read_s)) = opened {
            drop(vision);
            gpu.wait(); // its VRAM is the experts' again before the prompt runs
            let vram = match (peak, before) {
                (Some(peak), Some((budget, before))) => format!("; VRAM in use {:.2} GB before, {:.2} at the most, of a budget of {:.2}", before as f64 / 1e9, peak as f64 / 1e9, budget as f64 / 1e9),
                _ => String::new(),
            };
            eprintln!("{id}: pictures new to the server: {new}; the vision part read in {read_s:.2} s, they were encoded in {:.2} s{vram}", t0.elapsed().as_secs_f64() - read_s);
        }
        if !pictures.is_empty() {
            eprintln!("{id}: pictures in the prompt: {}, {} of its {} tokens", pictures.len(), pictures.iter().map(|p| p.nx * p.ny).sum::<usize>(), prompt.len());
        }
        Ok((pictures, marks))
    }

    /// A request's body, its pictures looked at (`look`).
    pub(super) fn looked(&self, body: &[u8]) -> Result<(Json, Vec<Look>), String> {
        let mut body = parse(body)?;
        let looks = look(self.eyes.as_ref(), &mut body);
        Ok((body, looks))
    }
}
