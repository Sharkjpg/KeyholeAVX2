//! Whom the messages of a reply are for, held to fewer than the model would choose from where the request or the server says so. A header
//! says it before anything of its message is written, so there, and nowhere else, a call can be asked for or ruled out.

use super::*;
use crate::sampling::{most_likely_of, Row};
use crate::server::conversation::Tool;
use std::sync::Arc;

/// What a request says of the calls (`tool_choice`).
#[derive(Clone, PartialEq, Debug)]
enum Calls {
    Free,
    Never,
    /// One of these tools is to be called: at once, or behind one thought and one word on the way.
    Of(Vec<String>),
}

/// Follows a reply's tokens from the header that its prompt leaves open, and holds each header to whom its message may be for:
/// - Where the request rules calls out, the user, behind one thought at the most. (With `commentary` left to it, a model that wanted a call
///   said again and again that it would make one: 36 times, to the reply's limit.)
/// - Where it asks for a call, one of the tools, behind one thought and one message to `commentary` at the most. (Without that one, the model's
///   word for it, of which `=` is a token, led to the one tool that begins so too, and not to the one it had just thought of.)
/// - Once the server has closed the thinking, not the model itself, which would else take it up again in its next message.
///
/// Any other header is the model's own, but for one in another's name, behind which it would make up a tool's result: the turn ends there.
pub struct Recipients {
    tok: Arc<Tokenizer>,
    marks: Marks,
    role: Vec<u32>,           // a header's first word, the assistant's name
    calls: Calls,
    tools: Vec<String>,
    thought: bool,            // a message to itself has been written
    told: bool,               // and one to `commentary`
    capped: bool,             // the server has closed the thinking
    header: Option<Vec<u32>>, // the open header from its `<|start|>` on, empty behind a message's end; None inside a message
}

impl Recipients {
    /// Those of the reply to `prompt`, which declared `tools`. `never`: it makes no call; `must`: it makes one, of any tool or of the one named.
    pub fn new(tok: Arc<Tokenizer>, prompt: &[u32], tools: &[Tool], never: bool, must: Option<Option<String>>) -> Recipients {
        let marks = Marks::of(&tok);
        let tools: Vec<String> = tools.iter().map(|t| t.name.clone()).collect();
        let calls = match must {
            _ if never => Calls::Never,
            Some(name) => Calls::Of(name.map_or(tools.clone(), |name| vec![name])),
            None => Calls::Free,
        };
        let begun = prompt.iter().rposition(|&t| t == marks.start).map_or(&[][..], |at| &prompt[at..]);
        let header = (!begun.contains(&marks.message)).then(|| begun.to_vec());
        let role = tok.encode_text("assistant");
        Recipients { tok, marks, role, calls, tools, thought: false, told: false, capped: false, header }
    }

    /// Whom the next message may be for; None: whomever the model says.
    fn left(&self) -> Option<Vec<&str>> {
        fn names(tools: &[String]) -> impl Iterator<Item = &str> {
            tools.iter().map(String::as_str)
        }
        let mut left: Vec<&str> = match &self.calls {
            Calls::Free if !self.capped => return None,
            Calls::Free if !self.tools.is_empty() => ["user", "commentary"].into_iter().chain(names(&self.tools)).collect(),
            Calls::Free | Calls::Never => vec!["user"],
            Calls::Of(asked) => (!self.told).then_some("commentary").into_iter().chain(names(asked)).collect(),
        };
        left.extend((!self.capped && !self.thought).then_some("self"));
        Some(left)
    }

    /// Whether a token of a header may be another than the model picks: any of the vocabulary's then, however unlikely.
    pub fn holds(&self) -> bool {
        self.left().is_some()
    }

    /// The header to `name`, its marks with it.
    fn to(&self, name: &str) -> Vec<u32> {
        [&[self.marks.start], &self.tok.encode_text(&format!("assistant to={name}"))[..], &[self.marks.message]].concat()
    }

    /// The reply's next token: `picked`, or where that would lead a header to nobody of those left, the likeliest by `row` that leads to one
    /// of them; and the turn's end in the place of another's name. `drawn`: the model picked it; one that the server writes in its place
    /// stands as it is.
    pub fn next(&mut self, picked: u32, drawn: bool, row: Row) -> u32 {
        let next = match (&self.header, self.left()) {
            (Some(header), Some(left)) if drawn => {
                let may: Vec<u32> = left.iter().map(|name| self.to(name)).filter(|to| to.starts_with(header)).filter_map(|to| to.get(header.len()).copied()).collect();
                let weight = |t: u32| match row.few {
                    Some(few) => few.iter().find(|c| c.0 == t).map_or(f32::NEG_INFINITY, |c| c.1),
                    None => row.logits[t as usize],
                };
                match may.is_empty() || may.contains(&picked) {
                    true => picked,
                    false => most_likely_of(&may.iter().map(|&t| (t, weight(t))).collect::<Vec<_>>()),
                }
            }
            (Some(header), None) if drawn && !header.is_empty() && self.role.get(header.len() - 1).is_some_and(|&t| t != picked) => self.marks.eot,
            _ => picked,
        };
        self.wrote(next, drawn);
        next
    }

    fn wrote(&mut self, token: u32, drawn: bool) {
        if token == self.marks.eom {
            self.capped |= !drawn; // the one message that the server ends is a thinking that has reached its cap
            self.header = Some(vec![]);
        } else if token == self.marks.start {
            self.header = Some(vec![token]);
        } else if let Some(mut header) = self.header.take() {
            header.push(token);
            if token != self.marks.message {
                self.header = Some(header);
            } else if header == self.to("self") {
                self.thought = true;
            } else if header == self.to("commentary") {
                self.told = true;
            } else if matches!(self.calls, Calls::Of(_)) {
                self.calls = Calls::Free; // the call has come
            }
        }
    }
}
