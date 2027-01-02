//! The format Muse Glimmer 1.5 reads and writes: messages, each behind a header that says whose it is and whom it is for. The model's turn is
//! as many of them as it takes: what it thinks is a message to itself, what it says on its way one to `commentary`, a call one to the tool,
//! and its answer the one to the user. A conversation is rendered into tokens as the model file's chat template
//! (`tokenizer.chat_template`, 17,034 characters) renders it, and the reply is read token by token into thinking, text and calls:
//!
//! ```text
//! <|begin_of_text|><|start|>system<|message|>..<|eot|><|start|>user<|message|>question<|eot|><|start|>assistant
//!  to=self<|message|>thinking<|eom|><|start|>assistant to=commentary<|message|>text<|eom|><|start|>assistant to=Read<|message|><atem:function_calls>
//! <atem:invoke name="Read">
//! <atem:parameter name="path">a.txt</atem:parameter>
//! </atem:invoke>
//! </atem:function_calls><|eot|><|start|>tool Read<|message|><tool_output name="Read">
//! result
//! </tool_output><|eot|><|start|>assistant
//!  to=user<|message|>answer<|eot|>
//! ```
//!
//! The prompt ends with `<|start|>assistant`, and the model writes the rest of the header itself. `<|eom|>` ends a message behind which the turn
//! goes on, `<|eot|>` the turn. A call is a message of its own, and its markup is text. A picture of a user's message or of a tool's result is
//! `<|image_start|>`, a `<|patch|>` for each of its tokens, `<|image_end|>`, where the message has it.
//!
//! Both halves go by the marks' numbers and never by their spelling, so a message, a file or a reply that writes `<|eot|>` says those
//! characters and nothing more. The rendering is checked against the file's own template (`lab/glimmerfixture.py`). Where it differs on
//! purpose:
//! - A conversation that the server still holds, in the context, in RAM or on the drive, goes on with the day it began on (`but_for_the_day`), where the
//!   template names today: the day stands in front of all that is said, and at every midnight the whole conversation would be read anew.
//! - The efforts are the APIs' (`effort`), where the template refuses the words it does not know. With `none` and no tools the prompt opens
//!   the answer, `<|start|>assistant to=user<|message|>`, so that nothing is thought.
//! - Arguments that are no JSON object (a call that a limit cut) are a call without parameters, where the template refuses them; and a tool's
//!   result that does not say which call it answers is the next one's of the calls before it.
//! - Text is text: the template breaks the `<|` of what a caller sends, and here it is also cut into tokens as text.

use crate::tokenizer::Tokenizer;

mod block;
mod reader;
mod recipients;
mod template;
#[cfg(test)]
mod tests;

pub use reader::Reader;
pub use recipients::Recipients;
pub use template::{but_for_the_day, effort, render, schema, Effort};

/// The marks a conversation is written and read with, for a check of a file's vocabulary; in the order of `Marks`.
pub const MARKS: [&str; 6] = ["<|begin_of_text|>", "<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|end_of_text|>"];

/// The context that the first Muse Glimmer was made for. It has the same marks as 1.5 and another system message, other efforts and no `commentary`.
pub const FIRST: u64 = 131_072;

/// The marks of a picture, which only a model that is shown pictures needs: its beginning, each of its places, its end.
pub const PICTURE_MARKS: [&str; 3] = ["<|image_start|>", "<|patch|>", "<|image_end|>"];

/// The marks' numbers in a model's vocabulary.
#[derive(Clone, Copy, Debug)]
pub struct Marks {
    /// Every prompt begins with it. It is the first of the control tokens, which stand behind all text in the vocabulary.
    pub begin: u32,
    /// A header begins, and ends where the message does.
    pub start: u32,
    pub message: u32,
    /// The end of a message, and that of the turn.
    pub eom: u32,
    pub eot: u32,
    /// The end of the text.
    pub end: u32,
}

impl Marks {
    pub fn of(tok: &Tokenizer) -> Marks {
        let [begin, start, message, eom, eot, end] = MARKS.map(|name| tok.special(name));
        Marks { begin, start, message, eom, eot, end }
    }
}

// A call's markup, as the template writes it, and what each of its opening tags begins with.
const CALLS: &str = "<atem:function_calls>";
const END_CALLS: &str = "</atem:function_calls>";
const INVOKE: &str = "<atem:invoke name=\"";
const END_INVOKE: &str = "</atem:invoke>";
const PARAMETER: &str = "<atem:parameter name=\"";
const END_PARAMETER: &str = "</atem:parameter>";
const TAG: &str = "<atem:";

/// The tags of a call that are text, by which a call shows that was written where none is read.
pub const TAGS: [&str; 2] = [CALLS, INVOKE];

/// Caller's text as the template writes it: what a special token or a picture's place begins with is broken.
fn esc(text: &str) -> String {
    text.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")
}
