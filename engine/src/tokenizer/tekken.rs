//! The pre-tokenizers `tekken` and `tekken-num3` (NemoChonk-Nano's, Mistral's tekken vocabularies), as llama.cpp cuts
//! text for them (llama-vocab.cpp, LLAMA_VOCAB_PRE_TYPE_TEKKEN and _NUM3): the first of these that matches, each as a
//! backtracking regex matches it, with the categories llama.cpp gives code points (`tekken_cats`):
//!   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
//!   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
//!   \p{N}                                          (tekken-num3: digits in groups of 3 from the right, then 1 or 2)
//!    ?[^\s\p{L}\p{N}]+[\r\n/]*
//!   \s*[\r\n]+ | \s+(?!\S) | \s+

use super::tekken_cats::{BITS, STARTS};

const N: u8 = 1;
const LU: u8 = 2;
const LL: u8 = 4;
const LO: u8 = 8;
const M: u8 = 16;
const SPACE: u8 = 32;
const LT: u8 = 64;
const LETTER: u8 = LU | LL | LO | LT;
const UPPER: u8 = LU | LT | LO | M;
const LOWER: u8 = LL | LO | M;

fn bits(c: char) -> u8 {
    BITS[STARTS.partition_point(|&s| s <= c as u32) - 1]
}

/// The pieces of `text` for `tekken` (`num3` false) or `tekken-num3`, each given to `each` as a part of `text`.
pub fn pieces_each(text: &str, num3: bool, each: &mut dyn FnMut(&str)) {
    let cs: Vec<char> = text.chars().collect();
    let k: Vec<u8> = cs.iter().map(|&c| bits(c)).collect();
    let n = cs.len();
    let has = |i: usize, b: u8| i < n && k[i] & b != 0;
    let prefix = |i: usize| i < n && cs[i] != '\r' && cs[i] != '\n' && k[i] & (LETTER | N) == 0;
    let punct = |i: usize| i < n && k[i] & (SPACE | LETTER | N) == 0;
    let run = |from: usize, b: u8| (from..n).take_while(|&i| k[i] & b != 0).count();
    // upper* lower+ at q: the upper run as long as it goes, given back one at a time until a lower one follows.
    let first = |q: usize| -> Option<usize> {
        let j = q + run(q, UPPER);
        (q..=j).rev().find(|&i| has(i, LOWER)).map(|i| i + run(i, LOWER))
    };
    // upper+ lower* at q.
    let second = |q: usize| -> Option<usize> {
        has(q, UPPER).then(|| {
            let j = q + run(q, UPPER);
            j + run(j, LOWER)
        })
    };
    let (mut pos, mut at) = (0, 0);
    while pos < n {
        let c = cs[pos];
        let p = prefix(pos);
        let end = None
            .or_else(|| if p { first(pos + 1) } else { None })
            .or_else(|| first(pos))
            .or_else(|| if p { second(pos + 1) } else { None })
            .or_else(|| second(pos))
            .or_else(|| {
                has(pos, N).then(|| {
                    if !num3 {
                        return pos + 1;
                    }
                    let r = run(pos, N);
                    pos + if r % 3 == 0 { 3 } else { r % 3 }
                })
            })
            .or_else(|| {
                let from = if c == ' ' && punct(pos + 1) { pos + 1 } else { pos };
                punct(from).then(|| {
                    let mut e = from + (from..n).take_while(|&i| punct(i)).count();
                    while e < n && matches!(cs[e], '\r' | '\n' | '/') {
                        e += 1;
                    }
                    e
                })
            })
            .unwrap_or_else(|| {
                let spaces = run(pos, SPACE);
                match cs[pos..pos + spaces].iter().rposition(|&c| c == '\r' || c == '\n') {
                    Some(i) => pos + i + 1,
                    None if spaces > 1 && pos + spaces < n => pos + spaces - 1,
                    None => pos + spaces.max(1),
                }
            });
        let bytes: usize = cs[pos..end].iter().map(|c| c.len_utf8()).sum();
        each(&text[at..at + bytes]);
        (pos, at) = (end, at + bytes);
    }
}

/// `tekken`'s split.
pub fn tekken_each(text: &str, each: &mut dyn FnMut(&str)) {
    pieces_each(text, false, each)
}

/// `tekken-num3`'s split.
pub fn tekken_num3_each(text: &str, each: &mut dyn FnMut(&str)) {
    pieces_each(text, true, each)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lens(text: &str, num3: bool) -> Vec<usize> {
        let mut out = vec![];
        pieces_each(text, num3, &mut |p| out.push(p.len()));
        out
    }

    /// Both splits cut every text of the fixture as llama.cpp's do (engine/fixtures/tekken-pieces.json, from
    /// `python -I lab/tekken.py pieces`).
    #[test]
    fn tekken_cuts_as_llama_cpp() {
        let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures/tekken-pieces.json")).unwrap();
        let crate::json::Json::Array(rows) = crate::json::Json::parse(&text).unwrap() else { panic!("not an array") };
        let want = |row: &crate::json::Json, key: &str| -> Vec<usize> {
            let crate::json::Json::Array(v) = row.get(key).unwrap() else { panic!("no {key}") };
            v.iter().map(|n| n.number().unwrap() as usize).collect()
        };
        for row in &rows {
            let t = row.get("text").and_then(|t| t.str()).unwrap();
            assert_eq!(lens(t, false), want(row, "tekken"), "tekken {t:?}");
            assert_eq!(lens(t, true), want(row, "num3"), "tekken-num3 {t:?}");
        }
        assert!(rows.len() >= 150, "{} texts", rows.len());
    }
}
