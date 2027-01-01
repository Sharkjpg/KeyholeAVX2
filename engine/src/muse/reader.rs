//! The reader of a reply: token by token into thinking, text and calls, by the marks' numbers.

use super::block::Block;
use super::*;
use crate::qwen::{Markup, CUT};
use crate::server::conversation::{whole, Event, Tool};

/// What a reply is in the middle of.
#[derive(Clone, Copy, PartialEq, Debug)]
enum State {
    /// Behind a message's end.
    Between,
    /// Behind `<|start|>`: whom the message is for, up to `<|message|>`.
    Header,
    Thinking,
    Text,
    /// A message to a tool: its block is read in `block`.
    Call,
}

/// A header's beginning, and the bytes that a name behind it has at most: what goes on otherwise is no header.
const TO: &str = "assistant to=";
const LONGEST: usize = 256;

/// Whether `header` is a header so far, or the beginning of one.
fn names(header: &str) -> bool {
    TO.starts_with(header) || header.strip_prefix(TO).is_some_and(|name| name.len() <= LONGEST && !name.contains(['\n', '<']))
}

/// Reads the model's reply token by token, from the header on that the prompt has begun. A message to `self` is thinking, one to a tool a
/// call (`Block`), and any other text for the user: that to `commentary`, which the model writes on its way, and the answer. All goes out as
/// it was written and as it comes, but for the bytes of a character whose last ones are still to come. A turn may hold several thoughts and
/// several texts: a blank line goes out between two, which a program shows as one.
///
/// Headers are no part of the reply. What stands where one belongs and is none goes out as text: the model wrote its answer without one. A
/// mark out of its place, and every other control token, gives nothing, but for a `<|message|>` that a call holds: that is the text it spells.
pub struct Reader {
    marks: Marks,
    tools: Vec<Tool>,
    state: State,
    header: String,     // the open header's text, that of the prompt with it
    block: Block,
    pending: Vec<u8>,   // bytes of a character whose last bytes are still to come
    fresh: bool,        // the open message has given nothing yet
    given: [bool; 2],   // whether a text has gone out in this reply, and whether a thought has
    markup: Markup,
}

impl Reader {
    /// A reader of the reply to `prompt`, which declared `tools`: it begins in the header that the prompt leaves open, or in the answer where
    /// the prompt ends with its header.
    pub fn new(tok: &Tokenizer, tools: &[Tool], prompt: &[u32]) -> Reader {
        let marks = Marks::of(tok);
        let answers = prompt.last() == Some(&marks.message);
        Reader {
            marks,
            tools: tools.iter().map(|t| Tool { name: t.name.clone(), description: String::new(), parameters: t.parameters.clone() }).collect(),
            state: if answers { State::Text } else { State::Header },
            header: "assistant".into(),
            block: Block::default(),
            pending: vec![],
            fresh: true,
            given: [false; 2],
            markup: Markup::default(),
        }
    }

    /// What the reply's calls came to, for the server's log.
    pub fn markup(&self) -> Markup {
        self.markup
    }

    /// Whether the reply is in its thinking, at the end of a whole character: where the server may close it, with `<|eom|>`.
    pub fn thinking(&self) -> bool {
        self.state == State::Thinking && self.pending.is_empty()
    }

    /// Whether the reply is in a text for the user, at the end of a whole character. (A call that must be made begins with its header:
    /// `Recipients`.)
    pub fn answers(&self) -> bool {
        self.state == State::Text && self.pending.is_empty()
    }

    /// Whether the reply stands behind a call that is whole, its block closed.
    pub fn called(&self) -> bool {
        self.state == State::Call && self.block.whole()
    }

    /// How the open call ends here, written as the template would have written the rest, if the reply is inside a string value of a call to a
    /// tool that takes a call cut short (it declares `CUT`), at the end of a whole character: the value's end, `CUT` set to the value's
    /// parameter, the call's end and the turn's. The server writes it where the reply's limit would cut the call.
    pub fn cut(&self) -> Option<String> {
        let (tool, key) = self.block.open_string().filter(|_| self.state == State::Call && self.pending.is_empty())?;
        self.tools.iter().find(|t| t.name == tool)?.parameters.get("properties")?.get(CUT)?;
        Some(format!("{END_PARAMETER}\n{PARAMETER}{CUT}\">{}{END_PARAMETER}\n{END_INVOKE}\n{END_CALLS}{}", esc(key), MARKS[4]))
    }

    /// What the reader holds back, given out for a reply that its limit ends, where no token comes. A call that is not whole stays unclosed:
    /// what the limit cut is never a call a client runs.
    pub fn rest(&mut self) -> Vec<Event> {
        let mut out = vec![];
        self.end(true, &mut out);
        out
    }

    /// The token `id`, whose text is `bytes`. Returns what it adds to the reply. `stop`: it ends the turn.
    pub fn push(&mut self, id: u32, bytes: &[u8], stop: bool) -> Vec<Event> {
        let (mut out, Marks { begin, start, message, eom, .. }) = (vec![], self.marks);
        if stop || id == eom || id == start {
            self.end(false, &mut out);
            if id == start {
                (self.state, self.header) = (State::Header, String::new());
            }
        } else if id < begin || id == message && self.state == State::Call {
            self.pending.extend(bytes);
            let text = whole(&mut self.pending, false);
            self.text(&text, &mut out);
        } else if id == message && matches!(self.state, State::Header | State::Between) {
            self.begin();
        }
        out
    }

    /// The header is whole, or there is none: the message begins.
    fn begin(&mut self) {
        let header = std::mem::take(&mut self.header);
        self.state = match header.strip_prefix(TO).map_or("", str::trim) {
            "self" => State::Thinking,
            "" | "commentary" | "user" => State::Text,
            tool => {
                self.block = Block::new(tool);
                State::Call
            }
        };
        self.fresh = true;
    }

    /// The open message ends, by a mark or, with `cut`, by the reply's limit.
    fn end(&mut self, cut: bool, out: &mut Vec<Event>) {
        let rest = whole(&mut self.pending, true);
        self.text(&rest, out);
        if self.state == State::Call {
            if let Some(text) = std::mem::take(&mut self.block).end(cut, &self.tools, &mut self.markup, out) {
                self.answer(&text, out);
            }
        }
        (self.state, self.header) = (State::Between, String::new());
    }

    fn text(&mut self, text: &str, out: &mut Vec<Event>) {
        match self.state {
            State::Between if text.trim().is_empty() => {}
            State::Between => self.answer(text, out),
            State::Header => {
                self.header += text;
                if !names(&self.header) {
                    let said = std::mem::take(&mut self.header);
                    self.answer(said.strip_prefix("assistant").unwrap_or(&said), out);
                }
            }
            State::Thinking | State::Text => self.give(text, out),
            State::Call => self.block.read(text, &self.tools, &mut self.markup, out),
        }
    }

    /// Text that stands where a message has no place for it, for the user to see: a message of its own.
    fn answer(&mut self, text: &str, out: &mut Vec<Event>) {
        (self.state, self.fresh) = (State::Text, true);
        self.give(text, out);
    }

    fn give(&mut self, text: &str, out: &mut Vec<Event>) {
        if text.is_empty() {
            return;
        }
        let thinks = self.state == State::Thinking;
        let apart = std::mem::replace(&mut self.given[thinks as usize], true) && self.fresh;
        self.fresh = false;
        let text = if apart { format!("\n\n{text}") } else { text.to_string() };
        out.push(if thinks { Event::Reasoning(text) } else { Event::Content(text) });
    }
}
