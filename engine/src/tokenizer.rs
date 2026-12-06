//! Text -> tokens: byte-level BPE from the vocabulary, merges and token types in the model file, with the
//! pre-tokenizer it names (`tokenizer.ggml.pre`): `qwen35` for Qwen3.8-Flash-Next, `qwen4`
//! for Qwen4-35B-A3B. Written to give what llama.cpp gives.
//!
//! The model file of Flash-Next asks for NFC normalization (`tokenizer.ggml.normalizer.nfc`); llama.cpp
//! applies it to SentencePiece-unigram vocabularies only, not to BPE, and neither does this tokenizer:
//! text already in NFC, which is nearly all text, is cut the same either way.

use crate::gguf::Gguf;
use std::collections::HashMap;
use std::sync::Mutex;

mod letters;

pub struct Tokenizer {
    ids: HashMap<String, u32>,  // token as stored (GPT-2 style) -> number
    ranks: HashMap<String, u32>, // "left right" -> position in the merge list; lower merges first
    special: Vec<(String, u32)>, // control and user-defined tokens, as written in text, longest first
    pre: fn(&str) -> Vec<String>, // the pre-tokenizer
    /// A piece that is a token of the vocabulary as a whole is that token, whatever the merges would make of it:
    /// llama.cpp's `ignore_merges`, which it sets for the pre-tokenizer `qwen4` (the regex of `qwen35`).
    whole: bool,
    kept: Mutex<Kept>, // the texts a render encoded, with their tokens (`encode_text_kept`)
}

/// The texts of at least KEPT_FROM bytes that the last render and this one encoded, each with its tokens
/// (`Tokenizer::encode_text_kept`): what a render begun now may take instead of encoding again.
#[derive(Default)]
struct Kept {
    last: HashMap<String, Vec<u32>>,
    now: HashMap<String, Vec<u32>>,
}

/// Texts shorter than this are encoded again: they cost less than finding them.
const KEPT_FROM: usize = 256;

/// Whether a render takes the tokens of the texts the render before it encoded (`encode_text_kept`);
/// KEYHOLE_KEPT_TOKENS=0: every text is encoded again, as before.
fn keeps() -> bool {
    static KEEPS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *KEEPS.get_or_init(|| std::env::var_os("KEYHOLE_KEPT_TOKENS").map_or(true, |v| v != "0"))
}

/// The byte a GPT-2 style vocabulary character stands for: the inverse of `gguf::text`.
fn byte_char(b: u8) -> char {
    char::from_u32(match b {
        0..=32 => 256 + b as u32,
        127..=160 => 289 + b as u32 - 127,
        173 => 323,
        _ => b as u32,
    })
    .unwrap()
}

/// What the pre-tokenizer `qwen35` tells apart: letters and marks (\p{L}, \p{M}), numbers (\p{N}),
/// whitespace (\s, the White_Space property, which is `char::is_whitespace`), anything else, and the end of the text.
#[derive(Clone, Copy, PartialEq)]
enum Class {
    Letter,
    Number,
    Space,
    Other,
    End,
}

fn class(cs: &[char], i: usize) -> Class {
    let Some(&c) = cs.get(i) else { return Class::End };
    let within = |table: &[u32]| table.partition_point(|&b| b <= c as u32) % 2 == 1;
    if within(&letters::LETTERS) {
        Class::Letter
    } else if within(&letters::NUMBERS) {
        Class::Number
    } else if c.is_whitespace() {
        Class::Space
    } else {
        Class::Other
    }
}

/// The pieces the pre-tokenizer `qwen35` cuts `text` into, step for step as llama.cpp's
/// `unicode_regex_split_custom_qwen35` does it, by the first of these that matches:
///   (?i:'s|'t|'re|'ve|'m|'ll|'d)
///   [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+      a word, with the character before it
///   \p{N}                                one digit
///    ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*       punctuation
///   \s*[\r\n]+
///   \s+(?!\S)
///   \s+
pub fn qwen_pieces(text: &str) -> Vec<String> {
    let cs: Vec<char> = text.chars().collect();
    let n = cs.len();
    let (mut out, mut start, mut pos) = (vec![], 0, 0);
    while pos < n {
        let (c, f) = (cs[pos], class(&cs, pos));
        let low = |k: usize| cs.get(pos + k).map(|c| c.to_ascii_lowercase()); // no other character lowers to these letters
        pos = if c == '\'' && matches!(low(1), Some('s' | 't' | 'm' | 'd')) {
            pos + 2
        } else if c == '\'' && matches!((low(1), low(2)), (Some('r'), Some('e')) | (Some('v'), Some('e')) | (Some('l'), Some('l'))) {
            pos + 3
        } else if c != '\r' && c != '\n' && f != Class::Number && (f == Class::Letter || class(&cs, pos + 1) == Class::Letter) {
            let mut end = pos + 1;
            while class(&cs, end) == Class::Letter {
                end += 1;
            }
            end
        } else if f == Class::Number {
            pos + 1
        } else if !matches!(if c == ' ' { class(&cs, pos + 1) } else { f }, Class::Space | Class::Letter | Class::Number) {
            let mut end = pos + (c == ' ') as usize;
            while class(&cs, end) == Class::Other {
                end += 1;
            }
            while end < n && (cs[end] == '\r' || cs[end] == '\n') {
                end += 1;
            }
            end
        } else {
            let spaces = cs[pos..].iter().take_while(|c| c.is_whitespace()).count();
            match cs[pos..pos + spaces].iter().rposition(|&c| c == '\r' || c == '\n') {
                Some(k) => pos + k + 1,
                None if spaces > 1 && pos + spaces < n => pos + spaces - 1,
                None => pos + spaces.max(1), // \s+, or a character none of the rules takes
            }
        };
        out.push(cs[start..pos].iter().collect());
        start = pos;
    }
    out
}

impl Tokenizer {
    pub fn new(g: &Gguf) -> Tokenizer {
        assert!(!g.tokens.is_empty() && !g.merges.is_empty(), "the model file has no vocabulary or merges");
        let ids = g.tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        let ranks = g.merges.iter().enumerate().map(|(i, m)| (m.clone(), i as u32)).collect();
        let mut special: Vec<_> = g.tokens.iter().zip(&g.token_types).enumerate().filter(|(_, (_, &t))| t == 3 || t == 4).map(|(i, (t, _))| (t.clone(), i as u32)).collect();
        special.sort_by_key(|(t, _)| std::cmp::Reverse(t.len()));
        let (pre, whole) = match g.strings.get("tokenizer.ggml.pre").map(String::as_str) {
            Some("qwen35") => (qwen_pieces as fn(&str) -> Vec<String>, false),
            Some("qwen4") => (qwen_pieces as fn(&str) -> Vec<String>, true),
            other => panic!("the model file's pre-tokenizer {other:?} is not one the engine knows (qwen35, qwen4)"),
        };
        Tokenizer { ids, ranks, special, pre, whole, kept: Mutex::new(Kept::default()) }
    }

    /// A render begins (`qwen::render`): the texts the one before encoded are what it may take, and those
    /// before that are let go. The server renders a request's whole conversation, most of it the last
    /// request's: a megabyte of text took some 100 ms to encode again.
    pub fn render_begins(&self) {
        let mut kept = self.kept.lock().unwrap();
        if !kept.now.is_empty() {
            kept.last = std::mem::take(&mut kept.now);
        }
    }

    /// Lets go of every text kept (`encode_text_kept`).
    pub fn forget(&self) {
        *self.kept.lock().unwrap() = Kept::default();
    }

    /// `encode_text`, of a text the last render or this one encoded, its tokens then: the same tokens,
    /// since they are what `encode_text` gave that same text.
    pub fn encode_text_kept(&self, text: &str) -> Vec<u32> {
        if text.len() < KEPT_FROM || !keeps() {
            return self.encode_text(text);
        }
        let mut kept = self.kept.lock().unwrap();
        let (key, tokens) = match kept.last.remove_entry(text) {
            Some(found) => found,
            None => match kept.now.get(text) {
                Some(tokens) => return tokens.clone(),
                None => (text.to_string(), self.encode_text(text)),
            },
        };
        kept.now.insert(key, tokens.clone());
        tokens
    }

    /// The number of the token written `<|im_start|>`, `<|im_end|>` ...
    pub fn special(&self, name: &str) -> u32 {
        self.id(name).unwrap_or_else(|| panic!("the vocabulary has no special token {name}"))
    }

    /// The number of the special token written `name`, if the vocabulary has one.
    pub fn id(&self, name: &str) -> Option<u32> {
        self.special.iter().find(|(t, _)| t == name).map(|&(_, id)| id)
    }

    /// The special token written at the start of `text`, if one is: its length in bytes and its number.
    pub fn special_at(&self, text: &str) -> Option<(usize, u32)> {
        self.special.iter().find(|(t, _)| text.starts_with(t.as_str())).map(|(t, id)| (t.len(), *id))
    }

    /// One piece: its bytes, as vocabulary characters, joined pair by pair, best merge first.
    fn bpe(&self, piece: &str, out: &mut Vec<u32>) {
        let mut parts: Vec<String> = piece.bytes().map(|b| byte_char(b).to_string()).collect();
        if self.whole {
            if let Some(&id) = self.ids.get(&parts.concat()) {
                out.push(id);
                return;
            }
        }
        let mut key = String::new();
        loop {
            let mut best: Option<(u32, usize)> = None;
            for k in 0..parts.len().saturating_sub(1) {
                key.clear();
                (key.push_str(&parts[k]), key.push(' '), key.push_str(&parts[k + 1]));
                if let Some(&r) = self.ranks.get(&key) {
                    if best.is_none_or(|(b, _)| r < b) {
                        best = Some((r, k));
                    }
                }
            }
            let Some((_, k)) = best else { break };
            let right = parts.remove(k + 1);
            parts[k].push_str(&right);
        }
        for p in parts {
            match self.ids.get(&p) {
                Some(&id) => out.push(id),
                None => out.extend(p.chars().map(|c| self.ids[&c.to_string()])), // as llama.cpp: byte by byte
            }
        }
    }

    /// Text to tokens. Special tokens written out in full (`<|im_start|>`) are single tokens.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = vec![];
        let mut plain = 0; // where the text since the last special token starts
        let mut i = 0;
        while i < text.len() {
            match self.special_at(&text[i..]) {
                Some((len, id)) => {
                    out.extend(self.encode_text(&text[plain..i]));
                    out.push(id);
                    i += len;
                    plain = i;
                }
                None => i += text[i..].chars().next().unwrap().len_utf8(),
            }
        }
        out.extend(self.encode_text(&text[plain..]));
        out
    }

    /// Text to tokens, all of it as text: `<|im_end|>` written in it is ordinary text, not the special token.
    pub fn encode_text(&self, text: &str) -> Vec<u32> {
        let mut out = vec![];
        (self.pre)(text).iter().for_each(|p| self.bpe(p, &mut out));
        out
    }
}

/// Today's date as YYYY-MM-DD (UTC), for the system message.
pub fn today() -> String {
    let days = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs() as i64 / 86400;
    let (z, era) = (days + 719468, (days + 719468).div_euclid(146097));
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (d, m) = (doy - (153 * mp + 2) / 5 + 1, if mp < 10 { mp + 3 } else { mp - 9 });
    format!("{:04}-{m:02}-{d:02}", yoe + era * 400 + (m <= 2) as i64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen_rule() {
        let cut = |s: &str| qwen_pieces(s);
        assert_eq!(cut("Hello, world!"), ["Hello", ",", " world", "!"]);
        assert_eq!(cut("123 4567"), ["1", "2", "3", " ", "4", "5", "6", "7"]); // one digit a piece
        assert_eq!(cut("don't I'LL"), ["don", "'t", " I", "'LL"]);
        assert_eq!(cut("a\n\n  b  \n"), ["a", "\n\n", " ", " b", "  \n"]);
        assert_eq!(cut("x  y\tz"), ["x", " ", " y", "\tz"]);
        assert_eq!(cut("end.\n"), ["end", ".\n"]);
        assert_eq!(cut("<|im_start|>"), ["<|", "im", "_start", "|>"]);
        assert_eq!(cut("  😀😀 "), [" ", " 😀😀", " "]);
        assert_eq!(cut("e\u{301}t\u{e9} नमस्ते"), ["e\u{301}t\u{e9}", " नमस्ते"]); // marks belong to the word
        assert_eq!(cut("Ⅻ½"), ["Ⅻ", "½"]); // letter numbers and fractions are numbers
        assert_eq!(cut("\u{2ebf0}\u{3000}x"), ["\u{2ebf0}", "\u{3000}x"]); // a letter of Unicode 15.1; an ideographic space
    }

    /// `encode_text_kept` gives what `encode_text` gives, over renders of texts that share most of their
    /// pieces with the render before: the same, edited inside, cut shorter, a prefix of another, repeated.
    #[test]
    fn kept_texts_are_encoded_as_anew() {
        let mut ids: HashMap<String, u32> = (0..=255u8).map(|b| (byte_char(b).to_string(), b as u32)).collect();
        let mut ranks = HashMap::new();
        for (r, (a, b)) in [("a", "b"), ("ab", "c"), ("Ġ", "a"), ("x", "y"), ("Ġ", "x")].into_iter().enumerate() {
            ranks.insert(format!("{a} {b}"), r as u32);
            let n = ids.len() as u32;
            ids.entry(format!("{a}{b}")).or_insert(n);
        }
        let tok = Tokenizer { ids, ranks, special: vec![], pre: qwen_pieces, whole: true, kept: Mutex::new(Kept::default()) };
        let mut state = 3u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as usize
        };
        let letters = ['a', 'b', 'c', 'x', 'y', ' ', '\n', 'é', '1'];
        let mut text = |n: usize| -> String { (0..n).map(|_| letters[next() % letters.len()]).collect() };
        let mut texts: Vec<String> = (0..40).map(|i| text(if i % 3 == 0 { 50 } else { 300 + i * 7 })).collect();
        for round in 0..30 {
            match round % 5 {
                0 => {
                    let k = round % texts.len();
                    let half = (texts[k].len() / 2..).find(|&i| texts[k].is_char_boundary(i)).unwrap();
                    texts[k].insert_str(half, "xy"); // an edit inside a text
                }
                1 => texts.truncate(texts.len() - 3), // a conversation shorter than the last
                2 => {
                    let k = round % texts.len();
                    let cut = (texts[k].len() / 3..).find(|&i| texts[k].is_char_boundary(i)).unwrap();
                    texts[k].truncate(cut); // a text that is a prefix of the one before
                }
                3 => {
                    let first = texts[0].clone();
                    texts.push(first); // the same text twice in one render
                }
                _ => texts.extend((0..4).map(|_| text(400))),
            }
            tok.render_begins();
            for t in &texts {
                assert_eq!(tok.encode_text_kept(t), tok.encode_text(t), "round {round}");
            }
        }
    }

    #[test]
    fn date() {
        assert_eq!(today().len(), 10);
    }
}
