//! The model of `serve` and `chat`, opened by the architecture its file names, and what a start of NemoChonk-Nano or Muse Glimmer refuses
//! before that: every flag and switch that is another model's. Each has exact mode alone, its drafting head's rule is fixed (--head, --mtp and
//! --no-mtp choose the file, and there is no --draft or --sure), and a flag that did nothing would leave its user thinking that it did.

use super::chat::{Loading, open_qwen};
use keyhole_engine::gguf::Gguf;
use keyhole_engine::glimmer;
use keyhole_engine::model::Model;
use keyhole_engine::nemo::{self, Opening};
use keyhole_engine::tiers::Trace;
use std::io;
use std::path::Path;
use std::time::Instant;

/// The flags that a start of NemoChonk-Nano takes, and whether a value follows each: those of either command, then `serve`'s
/// own and `chat`'s. --twin runs it on the CPU, by the kernels' twins: slow, the same text, for a check on a PC whose card is
/// busy or cannot hold it.
const FLAGS: [(&str, bool); 7] = [("--ctx", true), ("--vram-gb", true), ("--ram-gb", true), ("--head", true), ("--mtp", true), ("--no-mtp", false), ("--twin", false)];
const SERVES: [(&str, bool); 4] = [("--port", true), ("--name", true), ("--vision", true), ("--picture-tokens", true)];
const CHATS: [(&str, bool); 7] = [
    ("--reasoning", true),
    ("--temperature", true),
    ("--top-p", true),
    ("--top-k", true),
    ("--seed", true),
    ("--tokens", true),
    ("--show-reasoning", false),
];

/// A model beside Qwen's, by what a start of it takes: its name, why another model's flag would do nothing, the flags of either command and
/// `serve`'s own.
struct Own {
    name: &'static str,
    which: &'static str,
    flags: &'static [(&'static str, bool)],
    serves: &'static [(&'static str, bool)],
}

const NEMO: Own = Own { name: "NemoChonk-Nano", which: "waits for every expert it picks and runs its file's weights as they are", flags: &FLAGS, serves: &SERVES };

/// All of it lies in the card's memory, so there is no share of the card or of RAM to give it.
const GLIMMER: Own = Own {
    name: "Muse Glimmer",
    which: "has no experts, lies whole in the card's memory and runs its file's weights as they are",
    flags: &[("--ctx", true), ("--head", true), ("--mtp", true), ("--no-mtp", false), ("--twin", false)],
    serves: &SERVES,
};

/// The variables that would change another model's weights at the load, each a file's name. Empty is off for all of them, and
/// 0 where the second says so: the store takes any other KEYHOLE_MIX for a file (store/copy.rs `mix`).
const SWITCHES: [(&str, bool); 3] = [("KEYHOLE_LORA", true), ("KEYHOLE_MIX", false), ("KEYHOLE_FIXED8", true)];

/// GB of experts that the twin holds in its VRAM, which is RAM, where --vram-gb does not say.
const TWIN: f64 = 4.0;

/// Whether the file is of NemoChonk-Nano's architecture.
pub fn is_nemo(g: &Gguf) -> bool {
    g.strings.get("general.architecture").is_some_and(|a| a == nemo::shape::ARCH)
}

/// Whether the file is of Muse Glimmer's architecture: a dense model, with no experts to warm up.
pub fn is_glimmer(g: &Gguf) -> bool {
    g.strings.get("general.architecture").is_some_and(|a| a == glimmer::shape::ARCH)
}

/// Refuses, before the load, the flags and switches of a start that are not the model's whose header is `g`.
pub fn own_flags(args: &[String], g: &Gguf) -> io::Result<()> {
    let own = match () {
        _ if is_nemo(g) => NEMO,
        _ if is_glimmer(g) => GLIMMER,
        _ => return Ok(()),
    };
    own.others(args, &|name| std::env::var(name).ok()).map_or(Ok(()), |why| Err(io::Error::new(io::ErrorKind::InvalidInput, why)))
}

/// The error `e` of a start's flags, read before the model's header is; or, where the model is NemoChonk-Nano or Muse Glimmer and a flag is
/// not, that flag's refusal, for a value put right would be refused all the same. The header is read for it only here, where
/// the start has failed.
pub fn own_error(args: &[String], model: &Path, e: io::Error) -> io::Error {
    keyhole_engine::gguf::read(model).ok().and_then(|g| own_flags(args, &g).err()).unwrap_or(e)
}

/// What of a start's flags and switches is not NemoChonk-Nano's, in a sentence; None where all are. The start is `chat`'s where
/// the command, the first of `args` or the one behind the program's name, says so, else `serve`'s.
pub fn others(args: &[String], switch: &dyn Fn(&str) -> Option<String>) -> Option<String> {
    NEMO.others(args, switch)
}

/// The same of Muse Glimmer.
pub fn others_of_glimmer(args: &[String], switch: &dyn Fn(&str) -> Option<String>) -> Option<String> {
    GLIMMER.others(args, switch)
}

impl Own {
    fn others(&self, args: &[String], switch: &dyn Fn(&str) -> Option<String>) -> Option<String> {
        let own = if args.iter().take(2).any(|a| a == "chat") { &CHATS[..] } else { self.serves };
        let flags: Vec<&(&str, bool)> = self.flags.iter().chain(own).collect();
        let (mut found, mut rest) = (vec![], args.iter());
        while let Some(arg) = rest.next() {
            match flags.iter().find(|(name, _)| arg == name) {
                Some((_, true)) => drop(rest.next()),
                Some(_) => {}
                None if arg.starts_with("--") => found.push(arg.clone()),
                None => {}
            }
        }
        found.extend(SWITCHES.iter().filter(|(name, off)| switch(name).is_some_and(|v| !(v.is_empty() || *off && v == "0"))).map(|(name, _)| name.to_string()));
        let taken: Vec<&str> = flags.iter().map(|f| f.0).collect();
        (!found.is_empty()).then(|| format!("{} {} not for this model ({}), which {}; its flags: {}", found.join(", "), if found.len() == 1 { "is" } else { "are" }, self.name, self.which, taken.join(", ")))
    }
}

/// Opens the model whose header is `g`, with what `loading` read of the command line. `warm`: recorded routing, for a model with experts.
pub fn open_model(model: &Path, g: &Gguf, warm: Option<&Trace>, vram_gb: f64, ram_gb: f64, ctx: usize, loading: Loading) -> io::Result<Box<dyn Model>> {
    if is_glimmer(g) {
        let began = Instant::now();
        let m = glimmer::open(model, g, glimmer::Opening { ctx, held: None, aside: None, room: None, rounds: keyhole_engine::mma::rounded::asked(), writes: None, left: loading.eyes, twin: loading.twin, head: loading.head.0.map(|head| head.0) })?;
        eprintln!("{}", m.loaded(began.elapsed().as_secs_f64()));
        return Ok(Box::new(m));
    }
    let warm = warm.expect("the start has read the routing of a model with experts (chat.rs `before_load`)");
    if !is_nemo(g) {
        return Ok(Box::new(open_qwen(model, warm, vram_gb, ram_gb, ctx, loading)?));
    }
    let vram = if loading.twin && vram_gb.is_infinite() { TWIN } else { vram_gb };
    let how = Opening { vram, ram: (ram_gb * 1e9) as usize, ctx, rows: nemo::RUN, logits: nemo::SHORT, twin: loading.twin, still: false, record: false, top: None, head: loading.head.0.map(|head| head.0), list: None, ways: None, shapes: None };
    Ok(Box::new(nemo::open(model, g, warm, how)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A dense model's start takes no share of the card or of RAM, and says so by the flag's name.
    #[test]
    fn what_a_dense_model_has_not_is_refused_by_name() {
        let asked = |line: &str, set: &str| {
            let args: Vec<String> = line.split(' ').map(String::from).collect();
            others_of_glimmer(&args, &|name| (name == set).then(|| "a.gguf".to_string())).unwrap_or_default()
        };
        for line in ["engine serve m w --port 8081 --ctx 32768 --name --mine --head d.gguf --twin --vision v.gguf --picture-tokens 512", "serve m --port 8081 --mtp default", "serve m --no-mtp", "engine chat m --reasoning low --temperature 0 --top-p 1 --top-k 0 --seed 2 --tokens 50 --head d.gguf --show-reasoning"] {
            assert_eq!(asked(line, ""), "");
        }
        for flag in ["--vram-gb 7", "--ram-gb 20", "--no-wait 0", "--draft 3", "--ple p.gguf", "--shed 100", "--batch 512", "--still"] {
            let said = asked(&format!("engine serve m w --ctx 4096 {flag} --port 1"), "");
            assert!(said.starts_with(&format!("{} is not for this model (Muse Glimmer), which has no experts", flag.split(' ').next().unwrap())) && said.ends_with("; its flags: --ctx, --head, --mtp, --no-mtp, --twin, --port, --name, --vision, --picture-tokens"), "{flag}: {said}");
        }
        assert!(asked("engine chat m --port 1 --vram-gb 7", "KEYHOLE_LORA").starts_with("--port, --vram-gb, KEYHOLE_LORA are not for this model (Muse Glimmer)"));
    }

    #[test]
    fn what_is_another_model_s_is_refused_by_name() {
        let asked = |line: &str, set: &[(&str, &str)]| {
            let args: Vec<String> = line.split(' ').map(String::from).collect();
            others(&args, &|name| set.iter().find(|s| s.0 == name).map(|s| s.1.to_string())).unwrap_or_default()
        };
        for line in ["engine serve m w --port 8081 --ctx 32768 --ram-gb 20 --vram-gb 7 --name --mine --head h.gguf --twin --vision v.gguf --picture-tokens 512", "engine chat m w --reasoning low --temperature 0 --top-p 1 --top-k 0 --seed 2 --tokens 50 --head h.gguf --show-reasoning", "engine serve m w --port 8081 --mtp default --vision default", "engine serve m w --no-mtp"] {
            assert_eq!(asked(line, &[("KEYHOLE_LORA", "0"), ("KEYHOLE_MIX", ""), ("KEYHOLE_FIXED8", "0")]), "");
        }
        for flag in ["--no-wait 0", "--wanted 2", "--draft 3", "--sure 0.7", "--small-ram l.bin", "--ple p.gguf", "--shed 100", "--batch 512", "--still"] {
            let said = asked(&format!("engine serve m w --ctx 4096 {flag} --port 1"), &[]);
            assert!(said.starts_with(&format!("{} is not for this model (NemoChonk-Nano)", flag.split(' ').next().unwrap())), "{flag}: {said}");
        }
        // What the store would take for a file, and flags of the other command, which would do nothing.
        assert!(asked("engine serve m w", &[("KEYHOLE_MIX", "0")]).starts_with("KEYHOLE_MIX is not for this model"));
        assert!(asked("engine serve m w --temperature 0 --tokens 9", &[]).starts_with("--temperature, --tokens are not for this model"));
        assert!(asked("engine chat m w --port 8081 --vision v.gguf", &[]).starts_with("--port, --vision are not for this model"));
        let said = asked("engine serve m w --no-wait 0 --shed 9", &[("KEYHOLE_LORA", "a.gguf"), ("KEYHOLE_MIX", "1"), ("KEYHOLE_FIXED8", "b.gguf")]);
        assert!(said.starts_with("--no-wait, --shed, KEYHOLE_LORA, KEYHOLE_MIX, KEYHOLE_FIXED8 are not for this model"), "{said}");
    }
}
