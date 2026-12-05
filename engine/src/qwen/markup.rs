//! The pieces of the model's call markup that the reader of a reply tells apart: what a reply is in the middle
//! of, how a parameter's value is read and where it ends, the shapes other than the template's own, and a call
//! written without its wrapper.

use super::reader::Reader;
use crate::server::conversation::Event;
use crate::json::Json;

/// What a reply is in the middle of.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum State {
    Reasoning,
    Content,
    /// Between `<tool_call>` and `</tool_call>`: the call's text is read in `call`.
    Call,
}

/// The types a parameter's schema allows: its `type`, or those of its `anyOf` or `oneOf` variants; none if it says nothing.
fn types(schema: &Json) -> Vec<&str> {
    match schema.get("type") {
        Some(Json::String(t)) => vec![t.as_str()],
        Some(Json::Array(ts)) => ts.iter().filter_map(Json::str).collect(),
        _ => ["anyOf", "oneOf"].iter().filter_map(|k| match schema.get(k) {
            Some(Json::Array(variants)) => Some(variants.iter().flat_map(types)),
            _ => None,
        }).flatten().collect(),
    }
}

/// A parameter's value as JSON. The model writes every value as text; as llama.cpp reads it, text is a string
/// when the schema allows only strings, and otherwise JSON of a kind the schema allows if it reads as one
/// (an object, an array, a number, true, false, null), else a string. A parameter the schema does not
/// declare, or declares without a type, may be anything. llama.cpp holds the model to JSON with a grammar;
/// here nothing does, and the model writes Python's True, False and None at times (Qwen3.8-27B was seen to):
/// they are read as JSON's.
pub(super) fn value(text: &str, schema: Option<&Json>) -> Json {
    let allowed = schema.map(types).unwrap_or_default();
    if allowed.is_empty() || allowed.iter().any(|&t| t != "string") {
        let json = match text {
            "True" => "true",
            "False" => "false",
            "None" => "null",
            t => t,
        };
        if let Ok(v) = Json::parse(json) {
            let kind = match &v {
                Json::Object(_) => "object",
                Json::Array(_) => "array",
                Json::Number(_) => "number",
                Json::Bool(_) => "boolean",
                Json::Null => "null",
                Json::String(_) => "string",
            };
            if kind != "string" && (allowed.is_empty() || allowed.iter().any(|&t| t == kind || (kind == "number" && t == "integer"))) {
                return v;
            }
        }
    }
    Json::String(text.into())
}

/// Whether a parameter's value goes out as a JSON string whatever the model writes (`value`): its schema
/// allows strings and nothing else.
pub(super) fn string_only(schema: Option<&Json>) -> bool {
    let allowed = schema.map(types).unwrap_or_default();
    !allowed.is_empty() && allowed.iter().all(|&t| t == "string")
}

/// Where a parameter's value ends, as llama.cpp reads it; a string value's only where `closes` says.
pub(super) const END_VALUE: &str = "\n</parameter>\n";
/// That end but for the newline that ends its line, which may begin the next.
pub(super) const CLOSER_LINE: &str = "\n</parameter>";

/// What a "\n</parameter>\n" inside a string value is (`closes`).
#[derive(Debug, PartialEq)]
pub(super) enum Closer {
    /// The value's end.
    Ends,
    /// The value's own text: the value goes on.
    Own,
    /// More text is needed to tell.
    Wait,
}

/// What the "\n</parameter>\n" that `text` begins with is in a string value, by what follows it. The value's end when
/// a parameter's opener, `</function>` or another `</parameter>` follows it (white space before them). Else the
/// next line that can follow a value tells: another such closer first, and this one was the value's own text (a file
/// that holds the line); a line that opens a parameter or ends the call first, and the value ends here, and what lies
/// between is text the format has no place for (the model writing between its parameters). At the call's end (`last`)
/// with neither, the value ends here. A value that quotes a closer and a tag right after it cannot be told from its
/// end: it ends there.
pub(super) fn closes(text: &str, last: bool) -> Closer {
    const TAGS: [&str; 2] = ["<parameter", "</function>"];
    // What may follow a value's end right after it; the last, a closer written twice, as the model does at times (and
    // for a call opened by `<parameter=NAME>`, its end): the value ends at the first.
    const NEXT: [&str; 3] = ["<parameter", "</function>", "</parameter>"];
    let after = text[END_VALUE.len()..].trim_start();
    if NEXT.iter().any(|tag| after.starts_with(tag)) {
        return Closer::Ends;
    }
    if !last && NEXT.iter().any(|tag| tag.starts_with(after)) {
        return Closer::Wait;
    }
    let tail = &text[CLOSER_LINE.len()..]; // from the newline that ends the closer's line
    let closer = tail.find(END_VALUE);
    let tag = tail.match_indices('\n').map(|(i, _)| i).find(|&i| TAGS.iter().any(|tag| tail[i + 1..].trim_start_matches([' ', '\t']).starts_with(tag)));
    match (closer, tag) {
        (Some(closer), tag) if tag.is_none_or(|tag| closer < tag) => Closer::Own,
        (_, Some(_)) => Closer::Ends,
        _ if last => Closer::Ends,
        _ => Closer::Wait,
    }
}

/// The shapes other than the template's own that the reader reads as a call or as a part of one. Each is read only
/// where it cannot be the template's form, and those that give a call's name only for a tool the request declares
/// (`Reader::tool`). Prior art: docs/prior-art.md, "Strata".
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape {
    /// A call closed by the end of its block, without its `</function>`.
    NoFunctionEnd,
    /// A block whose calls were read and whose `</tool_call>` never came: the turn ended, or another block began.
    NoWrapperEnd,
    /// A block begun in the thinking: its `<tool_call>` ends the reasoning, as llama.cpp reads it.
    InThinking,
    /// The call as JSON inside the wrapper: `{"name": ..., "arguments": {...}}`.
    Json,
    /// `<parameter=NAME>` where `<function=NAME>` belongs.
    ParameterOpener,
    /// `<function=NAME>` at a line's start, with no `<tool_call>` before it, in the answer or the thinking, when the
    /// turn ends after it (`Draft`).
    Bare,
    /// A call after another in one wrapper.
    Second,
    /// An opener off by a token: `<function:NAME>`, `function=NAME>`, `<=NAME>`, `<NAME>`.
    OffOpener,
    /// `<function=NAME` and the line's end, with no `>`.
    NoGt,
    /// A value on its tag's line, up to `</parameter>`: `<parameter=KEY> value </parameter>`.
    OneLine,
    /// The arguments as one JSON object: after `<function=NAME>`, between `<arguments>` tags, or as the one
    /// parameter `arguments` of a tool that declares none of that name.
    OneObject,
    /// A damaged parameter opener: `<parameter=KEY: value` to the line's end, `<parameter=KEY` and the line's end,
    /// `<parameter name="KEY">`, `<KEY>value</KEY>`, for a parameter the tool declares.
    Damaged,
    /// A tool's name but for its spelling (`spelled`).
    Spelling,
    /// A `</parameter>` line inside a string value, read as the value's own text (`closes`).
    OwnCloser,
}

/// What the server's log calls each shape (`Shape`, in its order).
const SHAPES: [&str; 14] = [
    "calls without </function>",
    "blocks without </tool_call>",
    "blocks from the thinking",
    "calls as JSON in the wrapper",
    "calls with <parameter=NAME> as the opener",
    "calls without the wrapper",
    "second calls in one wrapper",
    "openers off by a token",
    "openers without their >",
    "values on their tag's line",
    "arguments as one JSON object",
    "damaged parameter openers",
    "names by their spelling",
    "closers read as a value's own text",
];

/// What a reply's call markup came to, for the server's log (counts only, never text): the blocks and the text that
/// gave no call, and the shapes other than the template's own that were read.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Markup {
    /// Blocks between `<tool_call>` and `</tool_call>` (or the turn's end) that gave no call: their text went out as
    /// text.
    pub unread: usize,
    /// Runs of text inside a call that the format has no place for, skipped.
    pub skipped: usize,
    /// Calls that went out without their closing brace, so that no client runs them: a value of theirs held a closer
    /// with a tag after it, and was cut there (`Reader::skip`).
    pub unrun: usize,
    /// How often each shape was read (`Shape`, in its order).
    pub shapes: [usize; 14],
}

impl Markup {
    /// The shapes read, in the log's words, with their counts.
    pub fn read(&self) -> Vec<(&'static str, usize)> {
        SHAPES.iter().copied().zip(self.shapes).collect()
    }

    pub(super) fn count(&mut self, shape: Shape) {
        self.shapes[shape as usize] += 1;
    }

    pub(super) fn add(&mut self, other: &Markup) {
        self.unread += other.unread;
        self.skipped += other.skipped;
        self.unrun += other.unrun;
        self.shapes.iter_mut().zip(other.shapes).for_each(|(a, b)| *a += b);
    }
}

/// Whether `name` is the declared tool's name `tool` but for its spelling: another case; `_`, `.`, `-` or `:` for a
/// run of `_`; `functions.` or `tools.` before it; or the tool's name from one of its `__` on alone (`write` and
/// `files__write` for `mcp__files__write`). A longer name than the tool's is never it: a tool Claude Code defers is
/// called by its full name, and must not be taken for a declared one whose name ends so.
pub(super) fn spelled(name: &str, tool: &str) -> bool {
    let plain = |s: &str| -> String {
        let s: String = s.chars().map(|c| if matches!(c, '.' | '-' | ':') { '_' } else { c.to_ascii_lowercase() }).collect();
        s.split('_').filter(|part| !part.is_empty()).collect::<Vec<_>>().join("_")
    };
    let name = plain(name.strip_prefix("functions.").or(name.strip_prefix("tools.")).unwrap_or(name));
    !name.is_empty() && std::iter::once(0).chain(tool.match_indices("__").map(|(i, _)| i + 2)).any(|from| plain(&tool[from..]) == name)
}

/// The characters a tool's or a parameter's name may have where the reader reads a drifted opener.
pub(super) fn name_char(c: char) -> bool {
    !c.is_whitespace() && !"<>=:/\"'{}".contains(c)
}

/// Follows text a character at a time: whether a line begins after `c`. A line that begins with ``` opens a block of
/// code or closes one (`fence`); `head` is the start of the line so far.
pub(super) fn follow(c: char, head: &mut String, fence: &mut bool) -> bool {
    if c != '\n' {
        if head.len() < 8 {
            head.push(c);
        }
        return false;
    }
    if head.trim_start().starts_with("```") {
        *fence = !*fence;
    }
    head.clear();
    true
}

/// How a call begins at the start of a block's text, or after a call in its wrapper (`Reader::opener`).
pub(super) enum Opener {
    /// More text is needed to tell.
    Wait,
    /// No call begins there.
    Not,
    /// A call of `name` begins, with an opener of `used` bytes, read in `shape` if not in the template's own; its name
    /// as written was the tool's but for its spelling (`spelled`).
    Call { name: String, used: usize, shape: Option<Shape>, spelled: bool },
}

/// A call written without its wrapper, in the reasoning or in the answer: it is read as a call only if the turn ends
/// after it with nothing but white space and more such calls, and otherwise it was the text's own (an example of the
/// format, a line of prose that begins with an opener), which then goes out as it was. Until then nothing of it goes
/// out.
pub(super) struct Draft {
    pub(super) reader: Reader,     // reads the text from the call on as an answer is read
    pub(super) events: Vec<Event>, // what that reader gave, held back
    pub(super) text: String,       // the text from the white space before the call on, as written
}

impl Draft {
    /// Whether the draft is no call, by what its reader gave from event `from` on: text, or text it skipped.
    pub(super) fn wrong(&self, from: usize) -> bool {
        self.events[from..].iter().any(|e| matches!(e, Event::Content(_) | Event::Reasoning(_))) || self.reader.markup.skipped > 0
    }

    /// Whether the draft, at the turn's end, is calls and nothing else, each with its arguments whole.
    pub(super) fn calls(&self) -> bool {
        let mut arguments: Vec<String> = vec![];
        for e in &self.events {
            match e {
                Event::Call(_) => arguments.push(String::new()),
                Event::Arguments(t) => arguments.last_mut().expect("arguments follow a call").push_str(t),
                Event::Content(t) if t.trim().is_empty() => {}
                _ => return false,
            }
        }
        self.reader.markup.skipped == 0 && !arguments.is_empty() && arguments.iter().all(|a| matches!(Json::parse(a), Ok(Json::Object(_))))
    }
}
