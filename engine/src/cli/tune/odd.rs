//! Shapes that give other bits than their kernel as built, in a tune (cli/tune.rs).
//!
//! Every shape of a kernel promises the bits of the kernel as built, and on some card one breaks the promise: a driver's
//! compiler may round a product and the sum behind it once or twice, and may choose otherwise in one text than in another.
//! The search leaves out the shapes that it sees do so. One that only a session shows is found here and left out, with the
//! other shapes of its kernel, and the rest is judged (`settle`). A default of the card may be such a shape too: then what
//! differs from the defaults is right, and what tells is the kernels as built.

use keyhole_engine::tune::file::Part;
use std::io;

/// An entry of a set of shapes, and the part it is of.
pub(super) type Entry = (Part, String);

/// What a load of two sets of shapes is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Does {
    /// The bits of the two compared, and where they are the same the session, by which they are judged.
    Both,
    Bits,
    Session,
}

impl Does {
    pub fn word(self) -> &'static str {
        match self {
            Does::Both => "both",
            Does::Bits => "bits",
            Does::Session => "session",
        }
    }

    pub fn of(word: &str) -> Option<Does> {
        [Does::Both, Does::Bits, Does::Session].into_iter().find(|d| d.word() == word)
    }
}

/// The loads at most that look for a kernel by halves: three find one of eight, four one of sixteen.
const LOOKS: usize = 8;

/// What stands before an entry's shape: its kernel, and of a step's the lengths it is for.
fn named(entry: &Entry) -> &str {
    entry.1.split('=').next().unwrap_or_default()
}

/// The kernel of an entry: a step's without its lengths, so that all of its shapes are looked at, and left out, together.
fn kernel(entry: &Entry) -> (Part, String) {
    let named = named(entry);
    (entry.0, if entry.0 == Part::Step { named.split('@').next().unwrap_or(named) } else { named }.to_string())
}

/// The entry that names the same kernel as built, at the same lengths. None for the placed kernels and the experts by
/// expert: their lists have no word for it, and the search holds their shapes to the default itself.
pub(super) fn as_built(entry: &Entry) -> Option<Entry> {
    matches!(entry.0, Part::Step | Part::Read | Part::Kq).then(|| (entry.0, format!("{}=built", named(entry))))
}

/// Whether `entry` gives a shape wherever `other` does: for the same kernel, at all of its lengths.
fn covers(entry: &Entry, other: &Entry) -> bool {
    let lengths = |e: &Entry| if e.0 == Part::Step { named(e).split_once('@').map(|(_, l)| l.split('+').map(String::from).collect::<Vec<_>>()) } else { None };
    kernel(entry) == kernel(other) && lengths(entry).is_none_or(|mine| lengths(other).is_some_and(|its| its.iter().all(|l| mine.contains(l))))
}

/// `found` with each of the defaults `odd` that it has no shape for as built.
fn replaced(found: &[Entry], odd: &[Entry]) -> Vec<Entry> {
    let more = odd.iter().filter(|o| !found.iter().any(|e| covers(e, o))).filter_map(as_built);
    found.iter().cloned().chain(more).collect()
}

/// The kernels of `entries`, each once.
fn kernels(entries: &[Entry]) -> Vec<(Part, String)> {
    let mut all: Vec<(Part, String)> = vec![];
    entries.iter().map(kernel).for_each(|k| if !all.contains(&k) { all.push(k) });
    all
}

/// Names as a sentence has them: "a", "a and b", "a, b and c".
fn listed(entries: &[Entry]) -> String {
    let names: Vec<String> = kernels(entries).into_iter().map(|k| k.1).collect();
    match names.split_last() {
        Some((last, [])) => last.clone(),
        Some((last, before)) => format!("{} and {last}", before.join(", ")),
        None => String::new(),
    }
}

/// What a tune found of shapes with other bits.
#[derive(Debug, Default)]
pub(super) struct Odd {
    /// The defaults that the search found so (search.rs `Found::odd`), each as its entry.
    pub defaults: Vec<Entry>,
    /// The shapes left out of those found, or of the tune checked.
    pub left: Vec<Entry>,
    /// The session found one of the defaults so, and no search had (none ran, or it did not see it).
    pub unnamed: bool,
}

impl Odd {
    /// Whether a load that has the defaults in one set cannot tell the other set's bits by them.
    pub fn defaults_differ(&self) -> bool {
        self.unnamed || !self.defaults.is_empty()
    }

    /// The sentences of it behind a verdict's own, each with a stop before it; `kept(part)`: whether that part's shapes are.
    pub fn said(&self, kept: &dyn Fn(Part) -> bool) -> String {
        let mut said = String::new();
        if !self.left.is_empty() {
            said += &format!(". The shapes of {} gave other bits in the session and were left out", listed(&self.left));
        }
        let (gone, stay): (Vec<Entry>, Vec<Entry>) = self.defaults.iter().cloned().partition(|d| kept(d.0));
        for (these, one, many) in [(gone, "was replaced", "were replaced"), (stay, "stays", "stay")] {
            match kernels(&these).len() {
                0 => {}
                1 => said += &format!(". The default shape of {} gives other last digits on this card than the kernel as built, and {one}", listed(&these)),
                _ => said += &format!(". The default shapes of {} give other last digits on this card than the kernels as built, and {many}", listed(&these)),
            }
        }
        if self.unnamed {
            said += ". One of the defaults gives other last digits on this card than its kernel as built";
        }
        said
    }
}

/// Judges the shapes `found` that give the bits of their kernels as built, and gives them with what `load` judged: with one
/// of them for every default of `odd` (as built where none was found). None where no shape found is left; what was left out
/// goes into `odd`.
///
/// `load` does one load of the model for the entries it is given over the defaults, beside the defaults with the second
/// list's entries over them, and says what differs between the two where something does. The first load compares the shapes
/// with the defaults and judges them: it is the only one where the bits are the same. Where they are not, or where a default
/// is known to have others than its kernel as built, one load compares the shapes with the kernels as built (`built`:
/// whether the model's lists have a word for them; NemoChonk-Nano's have none). Where those agree, what differed was a
/// default, and the session is run by itself. Where they do not, a kernel whose shapes give other bits is looked for by
/// halves, a load each, and left out, and the rest begins anew. Past LOOKS such loads every kernel not seen to be right is.
pub(super) fn settle<T>(found: &[Entry], odd: &mut Odd, built: bool, load: &mut dyn FnMut(Does, &[Entry], &[Entry]) -> io::Result<Result<Option<T>, String>>, say: &mut dyn FnMut(String)) -> io::Result<Option<(Vec<Entry>, T)>> {
    let reference = |entries: &[Entry]| -> Vec<Entry> { if built { entries.iter().filter_map(as_built).collect() } else { vec![] } };
    let texts = |entries: &[Entry]| entries.iter().map(|e| e.1.as_str()).collect::<Vec<_>>().join(",");
    let (mut found, mut right, mut looks) = (found.to_vec(), vec![], 0);
    loop {
        let over = replaced(&found, &odd.defaults);
        if odd.defaults.is_empty() {
            match load(Does::Both, &over, &[])? {
                Ok(judged) => return Ok(Some((over, judged.expect("a session's judgment")))),
                Err(why) => say(format!("other bits than the defaults: {why}")),
            }
        } else {
            let instead: Vec<Entry> = over.iter().filter(|e| odd.defaults.iter().any(|o| covers(e, o))).cloned().collect();
            say(format!("defaults of this card that give other bits than their kernels as built: {}; judged with {} in their place, and held to the kernels as built", texts(&odd.defaults), texts(&instead)));
        }
        let as_built = reference(&over);
        if !as_built.is_empty() {
            match load(Does::Bits, &over, &as_built)? {
                Ok(_) => {
                    odd.unnamed = odd.defaults.is_empty();
                    say("the bits of the kernels as built: the shapes are right, and the session compares them with the defaults by time alone".into());
                    let judged = load(Does::Session, &over, &[])?.map_err(io::Error::other)?;
                    return Ok(Some((over, judged.expect("a session's judgment"))));
                }
                Err(why) => say(format!("other bits than the kernels as built: {why}")),
            }
        }
        let all = kernels(&found);
        let mut suspects: Vec<(Part, String)> = all.iter().filter(|k| !right.contains(*k)).cloned().collect();
        while suspects.len() > 1 && looks < LOOKS {
            looks += 1;
            let rest = suspects.split_off(suspects.len().div_ceil(2));
            let these: Vec<Entry> = over.iter().filter(|e| suspects.contains(&kernel(e))).cloned().collect();
            match load(Does::Bits, &these, &reference(&these))? {
                Ok(_) => {
                    say(format!("the bits are right with the shapes of {} alone", listed(&these)));
                    right.append(&mut suspects);
                    suspects = rest;
                }
                Err(why) => say(format!("other bits with the shapes of {} alone: {why}", listed(&these))),
            }
        }
        // None is left to suspect where each half was right by itself, and all are not together: then no part is trusted.
        let gone = if suspects.is_empty() { all } else { suspects };
        let (left, rest): (Vec<Entry>, Vec<Entry>) = found.into_iter().partition(|e| gone.contains(&kernel(e)));
        say(format!("left out for other bits: {}", texts(&left)));
        odd.left.extend(left);
        found = rest;
        if found.is_empty() {
            return Ok(None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step(entries: &[&str]) -> Vec<Entry> {
        entries.iter().map(|e| (Part::Step, e.to_string())).collect()
    }

    /// `settle` on a card where the shapes found for the kernels `shapes` and the defaults of the kernels `defaults` give
    /// other bits than the kernels as built: what it comes to (the entries judged, if any were left), what it knows of other
    /// bits then, and the loads it took, each with how many entries were in the set judged.
    fn on(found: &[Entry], known: &[Entry], built: bool, shapes: &[&str], defaults: &[&str]) -> (Option<Vec<String>>, Odd, Vec<(Does, usize)>) {
        let (mut odd, mut loads) = (Odd { defaults: known.to_vec(), ..Default::default() }, vec![]);
        let settled = settle(found, &mut odd, built, &mut |does, over, reference| {
            loads.push((does, over.len()));
            let other = over.iter().find(|e| {
                let (name, as_built) = (kernel(e).1, e.1.ends_with("=built"));
                let beside_a_default = !reference.iter().any(|r| covers(r, e));
                !as_built && shapes.contains(&name.as_str()) || beside_a_default && defaults.contains(&name.as_str())
            });
            Ok(match other {
                Some(e) if does != Does::Session => Err(e.1.clone()),
                _ => Ok((does != Does::Bits).then_some(())),
            })
        }, &mut |_| ()).unwrap();
        (settled.map(|(over, ())| over.into_iter().map(|e| e.1).collect()), odd, loads)
    }

    const FOUND: [&str; 9] = ["a:1x2@1+2=x", "a:1x2@4=y", "b:1x2=x", "c:1x2=x", "d:1x2=x", "e:1x2=x", "f:1x2=x", "g:1x2=x", "h:1x2=x"];

    /// One load where every bit is right; an odd one among eight kernels found in three looks, left out at all its lengths
    /// and the rest judged; none left where the only kernel is odd.
    #[test]
    fn a_shape_with_other_bits_is_left_out_and_the_rest_judged() {
        let found = step(&FOUND);
        let (judged, odd, loads) = on(&found, &[], true, &[], &[]);
        assert_eq!((judged.unwrap(), loads, odd.defaults_differ(), odd.said(&|_| true).as_str()), (FOUND.map(String::from).to_vec(), vec![(Does::Both, 9)], false, ""));
        for (at, name) in ["a:1x2", "b:1x2", "c:1x2", "d:1x2", "e:1x2", "f:1x2", "g:1x2", "h:1x2"].iter().enumerate() {
            let (judged, odd, loads) = on(&found, &[], true, &[name], &[]);
            let (left, rest): (Vec<&str>, Vec<&str>) = FOUND.iter().partition(|e| e.starts_with(name));
            assert_eq!((judged.unwrap(), odd.left.iter().map(|e| e.1.as_str()).collect::<Vec<_>>()), (rest.iter().map(|e| e.to_string()).collect(), left), "{at}");
            assert!(loads.len() == 6 && loads[5].0 == Does::Both && loads[1..5].iter().all(|l| l.0 == Does::Bits), "{loads:?}");
            assert_eq!(odd.said(&|_| true), format!(". The shapes of {name} gave other bits in the session and were left out"));
        }
        let (none, odd, loads) = on(&step(&["a:1x2@1=x", "a:1x2@2=x"]), &[], true, &["a:1x2"], &[]);
        assert_eq!((none, odd.left.len(), loads), (None, 2, vec![(Does::Both, 2), (Does::Bits, 2)]));
        // Several: each found in its turn while there are looks, and then all that were not seen to be right.
        let (judged, odd, loads) = on(&found, &[], true, &["b:1x2", "g:1x2"], &[]);
        assert_eq!((judged.unwrap().len(), listed(&odd.left).as_str(), loads.len()), (7, "b:1x2 and g:1x2", 11));
        let many = step(&["a:1=x", "b:1=x", "c:1=x", "d:1=x", "e:1=x", "f:1=x", "g:1=x", "h:1=x", "i:1=x", "j:1=x", "k:1=x", "l:1=x"]);
        let (judged, odd, loads) = on(&many, &[], true, &["c:1", "f:1", "h:1", "k:1", "l:1"], &[]);
        assert!(judged.unwrap().iter().all(|e| !["c:1", "f:1", "h:1", "k:1", "l:1"].iter().any(|o| e.starts_with(o))) && odd.left.len() < 12 && loads.iter().filter(|l| l.0 == Does::Bits).count() <= LOOKS + 6, "{loads:?}");
    }

    /// A default with other bits than its kernel as built, known by the search: what was found takes its place, or the kernel
    /// as built where nothing was found for it, and the shapes are held to the kernels as built. One that no search named is
    /// found so by the session. Neither fails the shapes that are right, nor hides one that is not.
    #[test]
    fn a_default_with_other_bits_fails_no_shape() {
        let (found, known) = (step(&["class:16x2=2a16", "up:8x2@4=y", "q8:1x2=x"]), step(&["class:16x2=1a16e", "up:8x2@4=z", "up:8x2@6=z"]));
        let (judged, odd, loads) = on(&found, &known, true, &[], &["class:16x2", "up:8x2"]);
        assert_eq!((judged.unwrap(), loads), (["class:16x2=2a16", "up:8x2@4=y", "q8:1x2=x", "up:8x2@6=built"].map(String::from).to_vec(), vec![(Does::Bits, 4), (Does::Session, 4)]));
        assert_eq!(odd.said(&|part| part == Part::Step), ". The default shapes of class:16x2 and up:8x2 give other last digits on this card than the kernels as built, and were replaced");
        assert_eq!(Odd { defaults: known[..1].to_vec(), ..Default::default() }.said(&|_| false), ". The default shape of class:16x2 gives other last digits on this card than the kernel as built, and stays");
        let (judged, odd, loads) = on(&found, &[], true, &[], &["class:16x2"]);
        assert_eq!((judged.unwrap().len(), odd.unnamed, loads), (3, true, vec![(Does::Both, 3), (Does::Bits, 3), (Does::Session, 3)]));
        assert_eq!(odd.said(&|_| true), ". One of the defaults gives other last digits on this card than its kernel as built");
        // With a shape found that is odd too: it alone is left out, and its kernel's odd default goes for the kernel as built.
        let (judged, odd, loads) = on(&found, &known, true, &["class:16x2"], &["class:16x2", "up:8x2"]);
        assert_eq!((judged.unwrap(), listed(&odd.left).as_str()), (["up:8x2@4=y", "q8:1x2=x", "class:16x2=built", "up:8x2@6=built"].map(String::from).to_vec(), "class:16x2"));
        assert_eq!(loads.iter().map(|l| l.0).collect::<Vec<_>>(), [Does::Bits, Does::Bits, Does::Bits, Does::Bits, Does::Session]);
    }

    /// Without a word for the kernel as built the shapes are held to the defaults alone, NemoChonk-Nano's and the placed
    /// kernels'; and shapes that are right in every half and not together are all left out.
    #[test]
    fn the_defaults_hold_the_shapes_where_nothing_else_does() {
        let (judged, odd, loads) = on(&step(&FOUND), &[], false, &["f:1x2"], &[]);
        assert_eq!((judged.unwrap().len(), listed(&odd.left).as_str(), loads.len()), (8, "f:1x2", 5));
        let none = |found: &[Entry], most: usize| {
            let mut odd = Odd::default();
            let settled: Option<(Vec<Entry>, ())> = settle(found, &mut odd, true, &mut |_, over, _| Ok(if over.len() > most { Err("other".into()) } else { Ok(Some(())) }), &mut |_| ()).unwrap();
            (settled.is_none(), odd.left.len())
        };
        assert_eq!(none(&[(Part::Placed, "q8@8192:few=64x16x2x1".to_string())], 0), (true, 1));
        assert_eq!(none(&step(&FOUND), 5), (true, 9));
    }

    #[test]
    fn an_entry_and_the_kernel_it_is_of() {
        let of = |part: Part, e: &str| (part, e.to_string());
        assert_eq!(kernel(&of(Part::Step, "q8:260x8192@2+4=1x2a8")).1, "q8:260x8192");
        assert_eq!(kernel(&of(Part::Read, "q8@8192=64x4x8")).1, "q8@8192");
        assert_eq!(as_built(&of(Part::Read, "q8@8192=64x4x8")), Some(of(Part::Read, "q8@8192=built")));
        assert_eq!(as_built(&of(Part::Kq, "in:iq4xs=32x2")), Some(of(Part::Kq, "in:iq4xs=built")));
        assert_eq!(as_built(&of(Part::Many, "gate=16x1x256/w4")), None);
        let covered = |e: &str, o: &str| covers(&of(Part::Step, e), &of(Part::Step, o));
        assert!(covered("a:1x2@1+2=x", "a:1x2@2=y") && covered("a:1x2=x", "a:1x2@2=y") && covered("back=built", "back=4"));
        assert!(!covered("a:1x2@1+2=x", "a:1x2@4=y") && !covered("a:1x2@1=x", "a:1x2=y") && !covered("a:1x2=x", "b:1x2=y"));
    }
}
