//! What a `run` tells of itself while it goes on, for a program that shows it: with KEYHOLE_PROGRESS=1, which the app's
//! measurement sets (app/bench.mjs), a line `progress {JSON}` on standard output, at most one every 100 ms, and one more where a part
//! begins or ends. Without the variable no line is made and nothing for one is counted. The lines a run ends with (`report`) are the same
//! either way.
//!
//! Nothing is computed for a line but its text: its numbers are the counters that `report` prints at the end and the places of the
//! experts, which are gone through once a second at most. A number that a part has at its end alone is not in its lines before.
//!
//! `at` says which part of the run a line is of:
//!
//! - `loading`: `each` layer's experts, of which `vram` and `ram` are there so far, layer by layer, `all` that will be in the two
//! - `loaded`: the same once the load is over, and how many experts a token `picks` of a layer
//! - `reading`: `tokens` of the prompt `of` so many read in `s` seconds, the `pieces` that go through the model now, by their tokens, and
//!   for a model that says it the `layer` they are at of its `layers`; `read` at the prompt's end
//! - `writing`: `tokens` `of` so many written in `s` seconds and `passes`, the `text` since the line before, and the `newest` pass's
//!   behind it; `written` at the reply's end
//!
//! The last four also have, once there is something to divide, `ms`: a token's milliseconds so far by `gpu`, `cpu` and `drive`; `from`:
//! where the experts it picked lay, in percent of `vram`, `ram` and `drive`; and now and then `vram` and `ram`, for experts move.

use crate::gguf;
use crate::json::{object, Json};
use crate::report::Stats;
use crate::server::conversation::whole;
use std::cell::RefCell;
use std::io;
use std::path::Path;
use std::time::{Duration, Instant};

/// The least time between two lines of a part, and between two that go through the experts' places.
const EVERY: Duration = Duration::from_millis(100);
const PLACES: Duration = Duration::from_secs(1);

struct Told {
    line: Box<dyn FnMut(String)>,
    /// When the last line went out, and the last one with the experts' places.
    last: Option<Instant>,
    placed: Option<Instant>,
    /// When the prompt under way began, and what `reading` said of its pieces while no line was due: the next `layer` says it.
    began: Instant,
    pieces: Members,
}

thread_local! {
    /// None: the run tells nothing. A run is one thread's, which loads, reads and writes.
    static TOLD: RefCell<Option<Told>> = const { RefCell::new(None) };
}

fn tell(line: impl FnMut(String) + 'static) {
    TOLD.set(Some(Told { line: Box::new(line), last: None, placed: None, began: Instant::now(), pieces: vec![] }));
}

/// A run begins: whether it tells its progress is settled here.
pub fn begin() {
    if std::env::var("KEYHOLE_PROGRESS").is_ok_and(|v| v == "1") {
        tell(|line| println!("{line}"));
    }
}

/// Whether the run tells its progress.
pub fn on() -> bool {
    TOLD.with_borrow(Option::is_some)
}

/// The members of a line, in their order.
type Members = Vec<(&'static str, Json)>;

/// A line of the part `at`, where one is due or `now` asks for it: `make` gives what it says, and is asked only then.
fn say(at: &'static str, now: bool, make: impl FnOnce(&mut Told) -> Members) {
    TOLD.with_borrow_mut(|told| {
        let Some(told) = told.as_mut().filter(|told| now || told.last.is_none_or(|last| last.elapsed() >= EVERY)) else { return };
        let members = std::iter::once(("at", Json::from(at))).chain(make(told));
        let line = Json::Object(members.map(|(name, value)| (name.to_string(), value)).collect());
        (told.line)(format!("progress {line}"));
        told.last = Some(Instant::now());
    });
}

fn number(v: f64, places: usize) -> Json {
    Json::Number(format!("{v:.places$}"))
}

fn list(of: impl IntoIterator<Item = usize>) -> Json {
    Json::Array(of.into_iter().map(Json::from).collect())
}

/// The experts of each layer that VRAM holds, and those of the others that RAM does.
pub type Held = [Vec<usize>; 2];

/// `Held` by the experts' places: `slot` has each expert's in VRAM, layer behind layer, or `none`, and `ram` says whether RAM holds it.
pub fn held(layers: usize, each: usize, slot: &[u32], none: u32, ram: impl Fn(u32) -> bool) -> Held {
    let mut held = [vec![0; layers], vec![0; layers]];
    for (id, &slot) in slot[..layers * each].iter().enumerate() {
        if slot != none {
            held[0][id / each] += 1;
        } else if ram(id as u32) {
            held[1][id / each] += 1;
        }
    }
    held
}

fn places([vram, ram]: Held) -> Members {
    vec![("vram", list(vram)), ("ram", list(ram))]
}

/// The counters of a part so far (`report` prints the same at its end): what of them there is.
fn counted(s: &Stats) -> Members {
    let (tokens, picks) = (s.tokens as f64, (s.from_vram + s.from_ram + s.from_ssd) as f64);
    let ms = |seconds: f64| number(1e3 * seconds / tokens, 2);
    let share = |n: usize| number(100.0 * n as f64 / picks, 1);
    let mut out = vec![];
    if s.tokens > 0 {
        out.push(("ms", object([("gpu", ms(s.gpu)), ("cpu", ms(s.cpu_experts)), ("drive", ms(s.ssd))])));
    }
    if picks > 0.0 {
        out.push(("from", object([("vram", share(s.from_vram)), ("ram", share(s.from_ram)), ("drive", share(s.from_ssd))])));
    }
    out
}

/// Experts that a load brings to a place, in the order they come, each `layer * each + expert`, and how many of them are there.
pub type Coming<'a> = (&'a [u32], usize);

/// The load has brought so many of its experts to VRAM and to RAM. Those of layers past `layers`, a drafting head's, are not counted.
pub fn loading(layers: usize, each: usize, vram: Coming, ram: Coming) {
    say("loading", false, |_| {
        let own = |id: &&u32| (**id as usize) < layers * each;
        let by_layer = |(ids, here): Coming| {
            let mut n = vec![0; layers];
            ids[..here].iter().filter(own).for_each(|&id| n[id as usize / each] += 1);
            n
        };
        let all = [vram, ram].map(|(ids, _)| ids.iter().filter(own).count());
        [vec![("each", each.into())], places([by_layer(vram), by_layer(ram)]), vec![("all", list(all))]].concat()
    });
}

/// The load is over: a token `picks` so many of `each` layer's experts, which are where `held` says.
pub fn loaded(each: usize, picks: usize, held: impl FnOnce() -> Held) {
    say("loaded", true, |told| {
        told.placed = Some(Instant::now());
        [vec![("each", each.into()), ("picks", picks.into())], places(held())].concat()
    });
}

/// `pieces` of a prompt `of` so many tokens begin, `tokens` of it read before them.
pub fn reading(tokens: usize, of: usize, pieces: &[usize], stats: &Stats, held: impl FnOnce() -> Held) {
    TOLD.with_borrow_mut(|told| {
        let Some(told) = told else { return };
        if tokens == 0 {
            told.began = Instant::now();
        }
        told.pieces = vec![("tokens", tokens.into()), ("of", of.into()), ("pieces", list(pieces.iter().copied().filter(|&n| n > 0)))];
    });
    say("reading", tokens == 0, |told| [so_far(told), counted(stats), now_and_then(told, held)].concat());
}

/// The pieces that `reading` told of are at `layer` of `layers`, from 0. A long run of NemoChonk-Nano's takes seconds, and has counted the
/// picks of the layers behind it, but the milliseconds only at its end.
pub fn layer(layer: usize, layers: usize, stats: &Stats) {
    say("reading", false, |told| [so_far(told), vec![("layer", layer.into()), ("layers", layers.into())], counted(stats)].concat());
}

/// The prompt's pieces, where they are not told yet, and its seconds.
fn so_far(told: &mut Told) -> Members {
    let mut out = std::mem::take(&mut told.pieces);
    out.push(("s", number(told.began.elapsed().as_secs_f64(), 3)));
    out
}

/// The prompt is read.
pub fn read(tokens: usize, seconds: f64, stats: &Stats, held: impl FnOnce() -> Held) {
    say("read", true, |told| {
        told.placed = Some(Instant::now());
        [vec![("tokens", tokens.into()), ("of", tokens.into()), ("s", number(seconds, 3))], counted(stats), places(held())].concat()
    });
}

fn now_and_then(told: &mut Told, held: impl FnOnce() -> Held) -> Members {
    if told.placed.is_some_and(|placed| placed.elapsed() < PLACES) {
        return vec![];
    }
    told.placed = Some(Instant::now());
    places(held())
}

/// A reply as it is written: how far, and its text, of which `newest` is where the last pass's tokens begin.
pub struct Reply<'a> {
    pub tokens: usize,
    pub of: usize,
    pub passes: usize,
    pub seconds: f64,
    pub written: &'a [u32],
    pub newest: usize,
}

/// A pass of the reply is done; with `over` the reply.
pub fn wrote(reply: Reply, over: bool, text: &mut Text, stats: &Stats, held: impl FnOnce() -> Held) {
    say(if over { "written" } else { "writing" }, over, |told| {
        if over {
            told.placed = None; // the end's line has the places
        }
        let [text, newest] = text.since(reply.written, reply.newest);
        let own = vec![("tokens", reply.tokens.into()), ("of", reply.of.into()), ("passes", reply.passes.into()), ("s", number(reply.seconds, 3)), ("text", text.into()), ("newest", newest.into())];
        [own, counted(stats), now_and_then(told, held)].concat()
    });
}

/// The written tokens as text, a line's part at a time.
pub struct Text {
    pub vocab: Vec<String>,
    said: usize,
    /// Of a character whose tokens are not all there.
    half: Vec<u8>,
}

impl Text {
    /// For the model of this file, where the run tells its progress. Before the load, so that nothing comes between it and the prompt.
    pub fn of(model: &Path) -> io::Result<Option<Text>> {
        if !on() {
            return Ok(None);
        }
        Ok(Some(Text { vocab: gguf::read(model)?.tokens, said: 0, half: vec![] }))
    }

    /// The text of the tokens since the last call, up to the one at `newest` and from there on.
    fn since(&mut self, written: &[u32], newest: usize) -> [String; 2] {
        let from = [self.said, newest.max(self.said)];
        self.said = written.len();
        [from[0]..from[1], from[1]..written.len()].map(|tokens| {
            // A made-up model of the tests has no vocabulary.
            self.half.extend(written[tokens].iter().filter(|&&id| (id as usize) < self.vocab.len()).flat_map(|&id| gguf::bytes(&self.vocab, &[id])));
            whole(&mut self.half, false)
        })
    }
}

/// The lines that `run` tells on this thread, for the tests.
#[cfg(test)]
pub fn of(run: impl FnOnce()) -> Vec<Json> {
    let lines = std::rc::Rc::new(RefCell::new(vec![]));
    let own = lines.clone();
    tell(move |line| own.borrow_mut().push(line));
    run();
    TOLD.set(None);
    lines.take().iter().map(|line| Json::parse(line.strip_prefix("progress ").expect("a line of progress")).expect("JSON")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stats() -> Stats {
        Stats { tokens: 8, gpu: 0.02, ssd: 0.0008, cpu_experts: 0.004, from_vram: 2400, from_ram: 140, from_ssd: 20, ..Stats::default() }
    }

    /// Unasked, a run makes no line, and nothing that one would need: not the experts' places, not the vocabulary.
    #[test]
    fn unasked_nothing_is_made() {
        assert!(!on() && Text::of(Path::new("no such file")).unwrap().is_none());
        let never = || -> Held { panic!("the experts' places are gone through") };
        loading(2, 4, (&[0], 1), (&[], 0));
        loaded(4, 2, never);
        reading(0, 100, &[100], &Stats::default(), never);
        layer(1, 2, &stats());
        read(100, 1.0, &stats(), never);
    }

    /// What each line says, by numbers that `report` would print at the same moment.
    #[test]
    fn what_a_line_says() {
        let held = || [vec![3, 2], vec![1, 1]];
        let mut text = Text { vocab: ["a", "Ã", "©", "b"].map(String::from).to_vec(), said: 0, half: vec![] };
        let lines = of(|| {
            loaded(4, 2, held);
            reading(0, 2048, &[1024, 1024], &Stats::default(), held);
            read(2048, 0.95, &stats(), held);
            // é is two tokens of a byte each: the first of them waits for the second.
            wrote(Reply { tokens: 2, of: 8, passes: 1, seconds: 0.013, written: &[0, 1], newest: 1 }, true, &mut text, &stats(), held);
            wrote(Reply { tokens: 4, of: 8, passes: 2, seconds: 0.026, written: &[0, 1, 2, 3], newest: 3 }, true, &mut text, &stats(), held);
        });
        let ms = r#""ms":{"gpu":2.50,"cpu":0.50,"drive":0.10},"from":{"vram":93.8,"ram":5.5,"drive":0.8}"#;
        assert_eq!(lines[0].to_string(), r#"{"at":"loaded","each":4,"picks":2,"vram":[3,2],"ram":[1,1]}"#);
        assert_eq!(lines[1].to_string(), format!(r#"{{"at":"reading","tokens":0,"of":2048,"pieces":[1024,1024],"s":{}}}"#, lines[1].get("s").unwrap()));
        assert_eq!(lines[2].to_string(), format!(r#"{{"at":"read","tokens":2048,"of":2048,"s":0.950,{ms},"vram":[3,2],"ram":[1,1]}}"#));
        assert_eq!(lines[3].to_string(), format!(r#"{{"at":"written","tokens":2,"of":8,"passes":1,"s":0.013,"text":"a","newest":"",{ms},"vram":[3,2],"ram":[1,1]}}"#));
        assert_eq!(["text", "newest"].map(|key| lines[4].get(key).unwrap().text()), ["é", "b"]);
    }

    /// A line of a part at most every 100 ms, whatever is called; one where a part begins or ends at once.
    #[test]
    fn a_line_at_most_every_tenth_of_a_second() {
        let (ids, held) = ([0, 1, 4, 5, 8, 9], || [vec![1, 1], vec![0, 0]]);
        let lines = of(|| {
            for here in 0..=4 {
                loading(2, 4, (&ids, here), (&[2], 0));
            }
            loaded(4, 2, held);
            for piece in 0..4 {
                reading(300 * piece, 1200, &[300, 0], &stats(), held);
                (0..28).for_each(|at| layer(at, 28, &stats()));
            }
            read(1200, 0.8, &stats(), held);
        });
        let ats: Vec<String> = lines.iter().map(|line| line.get("at").unwrap().text()).collect();
        assert_eq!(ats, ["loading", "loaded", "reading", "read"]);
        // The experts of a third layer, a drafting head's, are not counted.
        assert_eq!(lines[0].to_string(), r#"{"at":"loading","each":4,"vram":[0,0],"ram":[0,0],"all":[4,1]}"#);
        assert_eq!(lines[2].get("pieces").unwrap().to_string(), "[300]");
        let later = of(|| {
            loading(2, 4, (&ids, 2), (&[2], 0));
            std::thread::sleep(EVERY);
            loading(2, 4, (&ids, 6), (&[2, 9], 2));
        });
        assert_eq!(later[1].to_string(), r#"{"at":"loading","each":4,"vram":[2,2],"ram":[1,0],"all":[4,1]}"#);
        // Pieces that begin while no line is due are told with the next one's layer, once.
        let later = of(|| {
            reading(0, 600, &[300], &stats(), held);
            reading(300, 600, &[300], &stats(), held);
            for at in 3..5 {
                std::thread::sleep(EVERY);
                layer(at, 28, &stats());
            }
        });
        let said = |line: &Json| ["tokens", "layer"].map(|key| line.get(key).map(Json::to_string));
        assert_eq!(later.iter().map(said).collect::<Vec<_>>(), [[Some("0".into()), None], [Some("300".into()), Some("3".into())], [None, Some("4".into())]]);
    }

    #[test]
    fn where_each_layers_experts_are() {
        assert_eq!(held(2, 3, &[7, 9, 0, 9, 9, 9, 0], 9, |id| id == 1 || id > 3), [vec![2, 0], vec![1, 2]]);
    }
}
