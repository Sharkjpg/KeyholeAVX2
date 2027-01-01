//! A message to a tool, read as it comes: the block of a call, its parameters into the members of a JSON object.

use super::*;
use crate::json::{quote, Json};
use crate::qwen::{self, Markup};
use crate::server::conversation::{Event, Tool};

/// How far a block is read.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
enum At {
    /// No call has begun.
    #[default]
    Opening,
    /// In a call, between its parameters.
    Call,
    /// In a parameter's value.
    Value,
    /// Behind a call's end.
    Ended,
    /// Behind the block's end.
    Over,
    /// Behind a call's end, and text has come that has no place there.
    Astray,
}

/// The block as the template writes it, `<atem:function_calls>\n<atem:invoke name="TOOL">\n<atem:parameter name="KEY">VALUE</atem:parameter>\n..`:
/// one call a message, and here as many as it holds. A call's arguments go out as a JSON object, a member once its parameter is whole. A value
/// that is a string by its schema (a file's content, a command) goes out as it comes: `,"KEY":"` once its tag is read, its text as it
/// arrives, and the closing quote at its end.
///
/// The object's own end goes out where the block has ended and nothing stands behind it, and not with the call's end tag: a value that quotes
/// the end of a call (a file about this format) ends there too soon, and the rest of its text then stands where none has a place. Such a
/// call stays unclosed, and so does one that the limit cut or whose value never ended: what goes out is never a call with half a value whose
/// arguments read as JSON.
#[derive(Default)]
pub(super) struct Block {
    to: String,      // whom the header names
    at: At,
    text: String,    // what has come and is not read yet
    name: String,    // the open call's tool
    members: usize,  // the members that its object has
    key: String,     // the open value's parameter
    string: bool,    // that value goes out as it comes
    written: String, // what has come of it, where it does not
}

/// What a tag names, which `text` goes on with behind `name="`, unescaped, and the bytes to the tag's end. None: more is to come.
fn named(text: &str) -> Option<(String, usize)> {
    let end = text.find(['"', '>'])?;
    let used = end + text[end..].find('>')? + 1;
    let marks = [("&lt;", "<"), ("&gt;", ">"), ("&quot;", "\""), ("&#39;", "'"), ("&amp;", "&")];
    Some((marks.iter().fold(text[..end].to_string(), |name, (from, to)| name.replace(from, to)), used))
}

/// Whether an `</atem:parameter>` ends the value it stands in, by the text `after` it. It does where a tag follows that can stand behind a
/// value. Else whichever comes first behind it tells: such a tag, and the value ends here, with text behind it that has no place; or another
/// `</atem:parameter>`, and this one is the value's own text (a file that holds one). None: more is needed to tell, but at the message's end
/// (`last`).
fn ends(after: &str, last: bool) -> Option<bool> {
    const TAGS: [&str; 3] = [PARAMETER, END_INVOKE, END_CALLS];
    let next = after.trim_start();
    if TAGS.iter().any(|tag| next.starts_with(tag)) {
        return Some(true);
    }
    if !last && TAGS.iter().any(|tag| tag.starts_with(next)) {
        return None;
    }
    let tag = TAGS.iter().filter_map(|tag| after.find(tag)).min();
    match after.find(END_PARAMETER) {
        Some(end) if tag.is_none_or(|tag| end < tag) => Some(false),
        _ => (last || tag.is_some()).then_some(true),
    }
}

impl Block {
    pub(super) fn new(to: &str) -> Block {
        Block { to: to.into(), ..Block::default() }
    }

    /// Whether the block has ended, its last call whole.
    pub(super) fn whole(&self) -> bool {
        self.at == At::Over
    }

    /// The tool and the parameter whose string is open here, its end not begun.
    pub(super) fn open_string(&self) -> Option<(&str, &str)> {
        (self.at == At::Value && self.string && !self.text.contains(END_PARAMETER)).then_some((&self.name, &self.key))
    }

    /// `text` has come.
    pub(super) fn read(&mut self, text: &str, tools: &[Tool], markup: &mut Markup, out: &mut Vec<Event>) {
        self.text += text;
        while self.step(false, tools, markup, out) {}
    }

    /// The message is over, or with `cut` the reply is, by its limit. Gives the text of one that has given no call, to go out as it was
    /// written; the first tags of a call that the limit cut are no text, as its header is none.
    pub(super) fn end(mut self, cut: bool, tools: &[Tool], markup: &mut Markup, out: &mut Vec<Event>) -> Option<String> {
        while self.step(!cut, tools, markup, out) {}
        let left = !self.text.trim().is_empty();
        match self.at {
            At::Opening => {
                let tags = self.text.trim_start();
                let said = left && !(cut && (tags.starts_with(TAG) || TAG.starts_with(tags)));
                markup.unread += said as usize;
                return said.then_some(self.text);
            }
            At::Over => self.close(out),
            At::Call | At::Ended if !cut && !left => self.close(out), // every parameter is whole, and tags alone are missing
            At::Call | At::Ended | At::Astray => markup.unrun += !cut as usize,
            At::Value => {}
        }
        None
    }

    /// Reads up to the next tag; false where more text is needed for that. `last`: none comes.
    fn step(&mut self, last: bool, tools: &[Tool], markup: &mut Markup, out: &mut Vec<Event>) -> bool {
        match self.at {
            At::Opening => {
                let Some(at) = self.text.find(INVOKE) else { return false };
                let Some((name, used)) = named(&self.text[at + INVOKE.len()..]) else { return false };
                markup.skipped += !matches!(self.text[..at].trim(), "" | CALLS) as usize;
                self.text.drain(..at + INVOKE.len() + used);
                self.begin(name, tools, out);
            }
            At::Call => {
                let next = [PARAMETER, END_INVOKE, END_CALLS].into_iter().filter_map(|tag| self.text.find(tag).map(|at| (at, tag))).min();
                let Some((at, tag)) = next else { return false };
                let mut used = at + tag.len();
                if tag == PARAMETER {
                    let Some((key, rest)) = named(&self.text[used..]) else { return false };
                    used += rest;
                    self.open(key, tools, out);
                } else {
                    self.at = if tag == END_INVOKE { At::Ended } else { At::Over };
                }
                markup.skipped += !self.text[..at].trim().is_empty() as usize;
                self.text.drain(..used);
            }
            At::Value => return self.go_on(last, tools, out),
            At::Ended => {
                self.text = self.text.trim_start().to_string();
                if self.text.starts_with(INVOKE) {
                    let Some((name, used)) = named(&self.text[INVOKE.len()..]) else { return false };
                    self.text.drain(..INVOKE.len() + used);
                    self.close(out);
                    self.begin(name, tools, out);
                } else if self.text.starts_with(END_CALLS) {
                    self.text.drain(..END_CALLS.len());
                    self.at = At::Over;
                } else if [INVOKE, END_CALLS].iter().any(|tag| tag.starts_with(&self.text)) {
                    return false;
                } else {
                    self.at = At::Astray;
                }
            }
            At::Over if self.text.trim().is_empty() => return false,
            At::Over => self.at = At::Astray,
            At::Astray => {
                self.text.clear();
                return false;
            }
        }
        true
    }

    /// A call begins: of the tool that its tag names, or where none of that name is declared, of the one that the header does.
    fn begin(&mut self, name: String, tools: &[Tool], out: &mut Vec<Event>) {
        let declared = |name: &str| tools.iter().any(|t| t.name == name);
        self.name = if name.is_empty() || !declared(&name) && declared(&self.to) { self.to.clone() } else { name };
        (self.at, self.members) = (At::Call, 0);
        out.push(Event::Call(self.name.clone()));
    }

    /// The call's object is whole.
    fn close(&mut self, out: &mut Vec<Event>) {
        out.push(Event::Arguments(if self.members == 0 { "{}" } else { "}" }.into()));
    }

    /// The schema of the open value's parameter, where the tool declares it.
    fn schema<'a>(&self, tools: &'a [Tool]) -> Option<&'a Json> {
        tools.iter().find(|t| t.name == self.name)?.parameters.get("properties")?.get(&self.key)
    }

    /// The next member of the call's object, up to its value.
    fn member(&mut self) -> String {
        let mut piece = if self.members == 0 { "{" } else { "," }.to_string();
        quote(&self.key, &mut piece);
        self.members += 1;
        piece + ":"
    }

    /// The parameter `key` begins.
    fn open(&mut self, key: String, tools: &[Tool], out: &mut Vec<Event>) {
        (self.at, self.key) = (At::Value, key);
        self.string = qwen::string_only(self.schema(tools));
        self.written.clear();
        if self.string {
            out.push(Event::Arguments(self.member() + "\""));
        }
    }

    /// Reads what has come of the open value, up to its end where that has come.
    fn go_on(&mut self, last: bool, tools: &[Tool], out: &mut Vec<Event>) -> bool {
        // What may be the start of its end stays back.
        let begun = || (1..END_PARAMETER.len()).rev().find(|&n| self.text.ends_with(&END_PARAMETER[..n])).unwrap_or(0);
        let found = self.text.find(END_PARAMETER);
        let ended = found.map(|at| ends(&self.text[at + END_PARAMETER.len()..], last));
        let ready = match (found, ended) {
            (Some(at), Some(Some(false))) => at + END_PARAMETER.len(), // it is the value's own
            (Some(at), _) => at,
            (None, _) => self.text.len() - begun(),
        };
        let said: String = self.text.drain(..ready).collect();
        if !self.string {
            self.written += &said;
        } else if !said.is_empty() {
            let mut piece = String::new();
            quote(&said, &mut piece);
            out.push(Event::Arguments(piece[1..piece.len() - 1].into()));
        }
        if ended == Some(Some(true)) {
            self.text.drain(..END_PARAMETER.len());
            let end = match self.string {
                true => "\"".into(),
                false => self.member() + &qwen::value(&self.written, self.schema(tools)).to_string(),
            };
            out.push(Event::Arguments(end));
            self.at = At::Call;
        }
        matches!(ended, Some(Some(_)))
    }
}
