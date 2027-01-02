//! Which drafting head or draft model a start writes with, for models of other people's making too. Each architecture has its own
//! kind of it (`Kind`): Qwen's and NemoChonk-Nano's a head of one more block (`mtp-*.gguf`), Muse Glimmer's a small model (`dflash*.gguf`).
//! - `--head FILE`: that file's, and a file that does not fit the model stops the load, as it always has.
//! - `--mtp default` (or `auto`): the first that fits the model of, in this order, the files of its kind in the model's folder, in the
//!   folders beside it and in those of the app's models' folder (`sources::beside`; the catalog keeps Qwen4-35B-A3B's head in
//!   Qwen4-35B-A3B-GGUF), and, of Qwen's, the model's own file where it holds its head as a last layer (`nextn_predict_layers`) in a
//!   packing the head's kernels read.
//! - `--mtp FILE`: that file's.
//! - `--mtp off` (or `none`), `--no-mtp`: none.
//!
//! One chosen with --mtp that does not fit the model, or a default that finds none, is said on a line of the load's and the model writes
//! without: the text is the same, written a token a pass. A fine-tune's may fit and still draft worse (its weights drifted from the base
//! model's); the drafts kept are said for every reply (KEYHOLE_TURNS) and by `run`, which is how to judge whether it helps.

use crate::gguf::{self, Gguf};
use crate::{glimmer, nemo, qwen4, sources};
use std::io;
use std::path::{Path, PathBuf};

/// How it is chosen (module documentation).
#[derive(Debug, Clone, PartialEq)]
pub enum Mode {
    Strict(PathBuf),
    Default,
    Custom(PathBuf),
    Off,
}

impl Mode {
    /// The mode's word, as `inspect` and /v1/models say it.
    pub fn word(&self) -> &'static str {
        match self {
            Mode::Strict(_) => "head",
            Mode::Default => "default",
            Mode::Custom(_) => "custom",
            Mode::Off => "off",
        }
    }
}

/// The mode from the flags; None where none of --head, --mtp and --no-mtp is given (nothing drafts).
pub fn mode(args: &[String]) -> io::Result<Option<Mode>> {
    // A value is a word that is not another flag: `--head --ctx 4096` gives no file named --ctx.
    let value = |name: &str| args.iter().position(|a| a == name).map(|i| args.get(i + 1).filter(|v| !v.is_empty() && !v.starts_with("--")).cloned().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, format!("{name} needs a value after it"))));
    let head = value("--head").transpose()?;
    let mtp = value("--mtp").transpose()?;
    let off = args.iter().any(|a| a == "--no-mtp");
    let given = [head.is_some(), mtp.is_some(), off].iter().filter(|&&b| b).count();
    if given > 1 {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "give one of --head FILE, --mtp default|off|FILE and --no-mtp"));
    }
    Ok(match (head, mtp, off) {
        (Some(file), _, _) => Some(Mode::Strict(PathBuf::from(file))),
        (_, _, true) => Some(Mode::Off),
        (_, Some(m), _) => Some(match m.as_str() {
            "default" | "auto" => Mode::Default,
            "off" | "none" | "0" => Mode::Off,
            file => Mode::Custom(PathBuf::from(file)),
        }),
        _ => None,
    })
}

/// What drafts for the models of an architecture.
struct Kind {
    what: &'static str,
    /// Whether a file is one, by its name in small letters; and the packings in their names that are tried first.
    named: fn(&str) -> bool,
    first: &'static [&'static str],
    /// Whether the model's own file may hold one.
    own: bool,
    /// The packing of the one in the second header if it fits the model of the first, or why not.
    fits: fn(&Gguf, &Gguf) -> Result<u32, String>,
    /// What there is to say of a file that fits.
    note: fn(&Path) -> Option<String>,
}

fn kind(g: &Gguf) -> Kind {
    if g.strings.get("general.architecture").is_some_and(|a| a == glimmer::shape::ARCH) {
        return Kind { what: "draft model", named: |name| name.contains("dflash"), first: &["Q4_K", "Q4_0"], own: false, fits: glimmer::head::fits, note: |_| None };
    }
    if g.strings.get("general.architecture").is_some_and(|a| a == nemo::shape::ARCH) {
        return Kind { what: "drafting head", named: |name| name.starts_with("mtp-"), first: &["Q8_0"], own: false, fits: nemo::head::fits, note: |_| None };
    }
    // The 4-bit copy first, as the app takes it for the files whose experts are 4 or 5 bits.
    Kind { what: "drafting head", named: |name| name.starts_with("mtp-"), first: &["Q4_0"], own: true, fits: qwen4::mtp::fits, note: qwen4::mtp::earlier }
}

/// The files `--mtp default` tries, in order (module documentation).
fn candidates(model: &Path, kind: &Kind) -> Vec<PathBuf> {
    let own = kind.own.then(|| model.to_path_buf());
    sources::beside(model, kind.named, kind.first).into_iter().chain(own).collect()
}

/// What the flags choose for the model at `model` (header `g`): the file and its packing, or none, and the files tried that did
/// not fit, each with why; `note`, what there is to say of the file chosen.
#[derive(Debug, Default)]
pub struct Resolved {
    pub mode: Option<Mode>,
    pub file: Option<(PathBuf, String)>,
    pub refused: Vec<(PathBuf, String)>,
    pub note: Option<String>,
    /// "drafting head" or "draft model".
    pub what: &'static str,
}

/// What the flags choose (module documentation), checked against the model; nothing loaded, nothing said.
/// --head's file is checked too, for `inspect`: the load still stops at it where it does not fit.
pub fn resolve(args: &[String], model: &Path, g: &Gguf) -> io::Result<Resolved> {
    let kind = kind(g);
    let read = |p: &Path| if p == model { sources::read_model(p) } else { gguf::read(p) };
    let trial = |p: &Path| read(p).map_err(|e| e.to_string()).and_then(|h| (kind.fits)(g, &h)).map(gguf::type_name);
    let mode = mode(args)?;
    let mut out = Resolved { mode: mode.clone(), what: kind.what, ..Resolved::default() };
    let files = match &mode {
        None | Some(Mode::Off) => vec![],
        Some(Mode::Strict(file) | Mode::Custom(file)) => vec![file.clone()],
        Some(Mode::Default) => candidates(model, &kind),
    };
    for file in files {
        match trial(&file) {
            Ok(typ) => {
                out.note = (kind.note)(&file);
                out.file = Some((file, typ));
                break;
            }
            // The model's own file is tried last by default, and most models' files hold no head: not a refusal to say,
            // unless it holds one the engine cannot draft with.
            Err(why) if mode == Some(Mode::Default) && file.as_path() == model && why.contains("not a head") => {}
            Err(why) => out.refused.push((file, why)),
        }
    }
    Ok(out)
}

/// What a start writes with: the file for the load, or None, from the flags' mode, with a line that says which and why.
/// `model` is the model's file, `g` its header as the load reads it (with --ple's table).
pub fn choose(args: &[String], model: &Path, g: &Gguf) -> io::Result<Option<PathBuf>> {
    if let Some(Mode::Strict(file)) = mode(args)? {
        if let Some(note) = (kind(g).note)(&file) {
            println!("MTP: warning: {note}");
        }
        return Ok(Some(file)); // the load checks it and stops at a misfit, as before --mtp
    }
    let r = resolve(args, model, g)?;
    let own = |p: &Path| if p == model { " (the model file's own head layer)" } else { "" };
    let refused = || r.refused.iter().map(|(p, why)| format!("{}: {why}", p.display())).collect::<Vec<_>>().join("; ");
    match (&r.mode, &r.file) {
        (None, _) => {}
        (Some(Mode::Off), _) => println!("MTP: off: the model writes without a {}", r.what),
        (Some(m), Some((file, typ))) => {
            println!("MTP: {}, {} ({typ}){}", m.word(), file.display(), own(file));
            if let Some(note) = &r.note {
                println!("MTP: warning: {note}");
            }
        }
        (Some(Mode::Custom(_)), None) => println!("MTP: warning: {}; writing without a {}", refused(), r.what),
        (Some(_), None) => {
            let tried = if r.refused.is_empty() { String::new() } else { format!(" ({})", refused()) };
            println!("MTP: warning: no {} fits this model beside it or in its file{tried}; writing without one", r.what);
        }
    }
    Ok(r.file.map(|(file, _)| file))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_flags_give_the_mode() {
        let args = |line: &str| -> Vec<String> { line.split_whitespace().map(String::from).collect() };
        let m = |line: &str| mode(&args(line)).unwrap();
        assert_eq!(m("run m w"), None);
        assert_eq!(m("run m w --head h.gguf --draft 3"), Some(Mode::Strict("h.gguf".into())));
        assert_eq!(m("run m w --mtp default"), Some(Mode::Default));
        assert_eq!(m("run m w --mtp auto"), Some(Mode::Default));
        assert_eq!(m("run m w --mtp off"), Some(Mode::Off));
        assert_eq!(m("run m w --no-mtp"), Some(Mode::Off));
        assert_eq!(m("run m w --mtp C:/heads/mtp.gguf"), Some(Mode::Custom("C:/heads/mtp.gguf".into())));
        assert!(mode(&args("run m w --mtp default --head h.gguf")).is_err());
        assert!(mode(&args("run m w --no-mtp --mtp default")).is_err());
        assert!(mode(&args("run m w --mtp")).err().unwrap().to_string().contains("--mtp needs a value"));
    }
}
