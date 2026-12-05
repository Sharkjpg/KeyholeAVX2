//! The chat format of the model a server runs: the template its prompts are rendered by (qwen.rs).

use crate::gguf::Gguf;
use crate::qwen;
use crate::tokenizer::Tokenizer;

/// The chat format of a model: how a conversation becomes its tokens, and its reply events.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Format {
    /// Qwen3.8-Flash-Next's (qwen.rs).
    Qwen,
    /// Qwen's format and reader, with another template of its file: Qwen4-35B-A3B's (`qwen::qwen4exp`).
    Templated(qwen::Template),
}

impl Format {
    /// The format of the model in `g`, by its architecture, and by its chat template too, since Qwen4-35B-A3B's
    /// is not Flash-Next's. (Qwen3.8-27B, `qwen35`, has the same tokens but another chat template in its file,
    /// which `qwen.rs` was not checked against.)
    pub fn of(g: &Gguf) -> Result<Format, String> {
        match g.strings.get("general.architecture").map(String::as_str) {
            Some("qwen4exp") => Ok(match qwen::qwen4exp(g.strings.get("tokenizer.chat_template").map(String::as_str)) {
                qwen::Template::FlashNext => Format::Qwen,
                template => Format::Templated(template),
            }),
            other => Err(format!("no chat format is known for the architecture {other:?} (qwen4exp)")),
        }
    }

    /// The template of the format (qwen.rs renders it and reads its replies).
    pub fn template(self) -> qwen::Template {
        match self {
            Format::Qwen => qwen::Template::FlashNext,
            Format::Templated(template) => template,
        }
    }

    /// The tokens that end the model's turn.
    pub(super) fn stops(self, tok: &Tokenizer) -> Vec<u32> {
        ["<|im_end|>", "<|endoftext|>"].iter().map(|t| tok.special(t)).collect()
    }
}
