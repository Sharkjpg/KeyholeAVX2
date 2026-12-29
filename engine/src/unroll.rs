//! Loops of a constant count written out, for drivers that compute a kernel's own arrays and vectors wrong
//! where a loop indexes them (`Gpu::unrolled`): AMD's for the RX 9000 cards under Windows up to 32.0.32029.2010
//! (Adrenalin 26.11.2). Such a variable stays in the card's scratch memory there, at a place that is not the thread's own
//! (results/cards.md, "What the driver does wrong on the RX 9000 cards"); one that is indexed at places known when the kernel is
//! compiled goes into registers.
//!
//! On an RX 9070 XT (RDNA4, drivers 32.0.31044.16 and 32.0.32029.2010), a function's array written or read at a
//! place a loop's counter gives came out wrong: TOP10's ten largest lost their places in the
//! threads after the first 64, SPLIT's nine words laid out other bytes, and the products of runs
//! of more than one position, which hold a row's sums in such arrays, gave other numbers
//! (`top10_is_the_cpus`, `the_kernel_lays_out_what_split_does`, `products_give_each_position_the_same`,
//! `dense_products_of_a_step_and_of_a_batch`, `experts_for_a_run_alone_and_by_expert`). The same
//! arrays at places known when the kernel is compiled were right. So `unroll` writes each loop
//! `for (var i = 0u; i < N; i++) { BODY }` whose N is known from the source's constants and the
//! pipeline's overrides, and whose body indexes one of the source's function arrays or vectors, as N blocks
//! `{ let i = 0u; BODY } { let i = 1u; BODY } ...`, in that order: every statement as before, in
//! the same order, at constant places. Only such loops: with every loop of a constant count written
//! out, a prompt's read went at 96.82 tok/s for 662.76. Vectors since 2026-12-29: the delta rule's preparation in 16 bits
//! (mma::delta16) filled three by such loops, and on an RX 9070 with that driver a prompt read so ended in no numbers.
//!
//! Loops whose count is not known, or whose body breaks, continues, returns or changes the
//! counter, are left as they are; so is a loop that would write out more than MOST copies.

use std::collections::HashMap;

/// The most copies of a body that a loop is written out into.
const MOST: u64 = 64;

/// The source with its loops of a constant count written out (the module's documentation).
/// `overrides`: the pipeline's values of the source's `override` declarations.
pub fn unroll(source: &str, overrides: &[(&str, f64)]) -> String {
    let mut known: HashMap<String, i64> = overrides.iter().filter(|(_, v)| v.fract() == 0.0).map(|(k, v)| (k.to_string(), *v as i64)).collect();
    // The source's constants, in order: each may use those before it.
    for line in source.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("const ") {
            if let Some((name, value)) = rest.split_once('=') {
                let name = name.split(':').next().unwrap_or("").trim();
                let value = value.split(';').next().unwrap_or("").trim();
                if let Some(v) = eval(value, &known) {
                    known.insert(name.to_string(), v);
                }
            }
        }
    }
    // The function's arrays and vectors: `var NAME: array<...>`, `var NAME: vec4<...>` or `var NAME = vec4(...)` (not `var<workgroup>` nor `var<storage>`).
    let arrays: Vec<String> = source
        .match_indices("var ")
        .filter_map(|(at, _)| {
            let rest = &source[at + 4..];
            let name = rest.trim_start().split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).next().filter(|name| !name.is_empty())?;
            let kind = rest.trim_start()[name.len()..].trim_start().strip_prefix([':', '='])?.trim_start();
            ["array<", "vec2", "vec3", "vec4"].iter().any(|of| kind.starts_with(of)).then(|| name.to_string())
        })
        .collect();
    let mut text = source.to_string();
    // From the last loop to the first, so that a loop's inner loops are written out before it is.
    let mut from = text.len();
    while let Some(at) = text[..from].rfind("for (var ") {
        if let Some((replaced, len)) = unrolled(&text[at..], &known, &arrays) {
            text.replace_range(at..at + len, &replaced);
        }
        from = at;
    }
    text
}

/// The loop at the start of `text` written out, and the length of the loop's text; None where it
/// is not a loop of a constant count that may be written out.
fn unrolled(text: &str, known: &HashMap<String, i64>, arrays: &[String]) -> Option<(String, usize)> {
    let open = text.find('(')?;
    let close = open + matching(&text[open..], '(', ')')?;
    let header = &text[open + 1..close];
    let parts: Vec<&str> = header.split(';').map(str::trim).collect();
    let [init, cond, step] = parts[..] else { return None };
    let (name, start) = init.strip_prefix("var ")?.split_once('=')?;
    let name = name.trim();
    if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return None;
    }
    let start = eval(start.trim(), known)?;
    let bound = eval(cond.strip_prefix(name)?.trim_start().strip_prefix('<')?.trim(), known)?;
    if step != format!("{name}++") && step != format!("{name} += 1u") && step != format!("{name} = {name} + 1u") {
        return None;
    }
    let brace = close + text[close..].find('{')?;
    if !text[close + 1..brace].trim().is_empty() {
        return None;
    }
    let end = brace + matching(&text[brace..], '{', '}')?;
    let body = &text[brace + 1..end];
    let count = bound - start;
    if !(0..=MOST as i64).contains(&count) || touches(body, name) || !arrays.iter().any(|a| indexes(body, a)) {
        return None;
    }
    let mut out = String::new();
    for i in start..bound {
        out += &format!("{{ let {name} = {i}u;{body}}}");
    }
    if count == 0 {
        out = "{}".to_string();
    }
    Some((out, end + 1))
}

/// Whether `body` indexes the array `name` (`name[`, `name` a whole word).
fn indexes(body: &str, name: &str) -> bool {
    body.match_indices(name).any(|(at, _)| {
        let before = body[..at].chars().next_back().is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_' || c == '.'));
        before && body[at + name.len()..].trim_start().starts_with('[')
    })
}

/// Whether a loop's body breaks, continues or returns, or changes its counter `name`.
fn touches(body: &str, name: &str) -> bool {
    let words = |s: &str| s.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).any(|w| w == "break" || w == "continue" || w == "return");
    if words(body) {
        return true;
    }
    let squeezed: String = body.chars().filter(|c| !c.is_whitespace()).collect();
    let bytes = squeezed.as_bytes();
    let mut i = 0;
    while let Some(at) = squeezed[i..].find(name) {
        let (a, b) = (i + at, i + at + name.len());
        let before_ok = a == 0 || !(bytes[a - 1].is_ascii_alphanumeric() || bytes[a - 1] == b'_' || bytes[a - 1] == b'.');
        let after_ok = b == bytes.len() || !(bytes[b].is_ascii_alphanumeric() || bytes[b] == b'_');
        if before_ok && after_ok {
            let rest = &squeezed[b..];
            if (rest.starts_with('=') && !rest.starts_with("==")) || rest.starts_with("++") || rest.starts_with("--") || ["+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="].iter().any(|op| rest.starts_with(op)) {
                return true;
            }
        }
        i = b;
    }
    false
}

/// The place in `text` (which starts with `open`) of the `close` that matches its first `open`.
fn matching(text: &str, open: char, close: char) -> Option<usize> {
    let mut depth = 0;
    for (i, c) in text.char_indices() {
        if c == open {
            depth += 1;
        } else if c == close {
            depth -= 1;
            if depth == 0 {
                return Some(i);
            }
        }
    }
    None
}

/// An integer expression of literals (`8u`, `3`), known names, + - * / % and parentheses.
fn eval(expr: &str, known: &HashMap<String, i64>) -> Option<i64> {
    let tokens = tokens(expr)?;
    let mut at = 0;
    let v = sum(&tokens, &mut at, known)?;
    (at == tokens.len()).then_some(v)
}

fn tokens(expr: &str) -> Option<Vec<String>> {
    let mut out = vec![];
    let chars: Vec<char> = expr.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
        } else if "+-*/%()".contains(c) {
            out.push(c.to_string());
            i += 1;
        } else if c.is_ascii_alphanumeric() || c == '_' {
            let s = i;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            out.push(chars[s..i].iter().collect());
        } else {
            return None;
        }
    }
    Some(out)
}

fn sum(t: &[String], at: &mut usize, known: &HashMap<String, i64>) -> Option<i64> {
    let mut v = product(t, at, known)?;
    while *at < t.len() && (t[*at] == "+" || t[*at] == "-") {
        let op = t[*at].clone();
        *at += 1;
        let w = product(t, at, known)?;
        v = if op == "+" { v.checked_add(w)? } else { v.checked_sub(w)? };
    }
    Some(v)
}

fn product(t: &[String], at: &mut usize, known: &HashMap<String, i64>) -> Option<i64> {
    let mut v = atom(t, at, known)?;
    while *at < t.len() && (t[*at] == "*" || t[*at] == "/" || t[*at] == "%") {
        let op = t[*at].clone();
        *at += 1;
        let w = atom(t, at, known)?;
        v = match op.as_str() {
            "*" => v.checked_mul(w)?,
            "/" => v.checked_div(w)?,
            _ => v.checked_rem(w)?,
        };
    }
    Some(v)
}

fn atom(t: &[String], at: &mut usize, known: &HashMap<String, i64>) -> Option<i64> {
    let tok = t.get(*at)?.clone();
    *at += 1;
    if tok == "(" {
        let v = sum(t, at, known)?;
        (t.get(*at)? == ")").then_some(())?;
        *at += 1;
        return Some(v);
    }
    if tok.starts_with(|c: char| c.is_ascii_digit()) {
        return tok.trim_end_matches(['u', 'i']).parse().ok();
    }
    known.get(&tok).copied()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_constant_loop_is_written_out_in_order() {
        let src = "const T = 3u;\nfn f() {\n    var a: array<f32, T>;\n    for (var t = 0u; t < T; t++) {\n        a[t] = b[t];\n    }\n}\n";
        let out = unroll(src, &[]);
        assert!(out.contains("{ let t = 0u;\n        a[t] = b[t];\n    }{ let t = 1u;"), "{out}");
        assert!(out.contains("{ let t = 2u;") && !out.contains("let t = 3u") && !out.contains("for ("), "{out}");
    }

    #[test]
    fn a_vector_filled_by_a_loop_counts_as_an_array() {
        for declared in ["var x: vec4<u32>;", "var x = vec4<f32>(0.0);", "var x = vec4(0.0);", "var two = vec2(0.0); var x: vec3<f32>;"] {
            let out = unroll(&format!("{declared}\nfor (var e = 0u; e < 3u; e++) {{ if (e < n) {{ x[e] = v[e]; }} }}\n"), &[]);
            assert!(out.contains("{ let e = 2u; if (e < n) { x[e] = v[e]; } }") && !out.contains("for ("), "{out}");
        }
        // A number of a buffer or of workgroup memory is no variable of the function's.
        for declared in ["var<workgroup> x: array<vec4<f32>, 4>;", "let x = vec4(0.0);", "var x = 0.0;"] {
            assert!(unroll(&format!("{declared}\nfor (var e = 0u; e < 3u; e++) {{ s += x[e]; }}\n"), &[]).contains("for (var"), "{declared}");
        }
    }

    #[test]
    fn nested_loops_and_overrides_and_products_of_constants() {
        let src = "override R: u32;\nconst T = 2u;\nconst S = 32u / R;\n  var acc: array<f32, 32>;\n  for (var i = 0u; i < R * T; i++) { for (var s = 0u; s < S; s++) { acc[i] += x[s]; } }\n";
        let out = unroll(src, &[("R", 16.0)]);
        assert_eq!(out.matches("let i = ").count(), 32, "{out}");
        assert_eq!(out.matches("let s = ").count(), 64, "{out}");
        assert!(!out.contains("for ("));
    }

    #[test]
    fn loops_that_cannot_be_written_out_are_left() {
        for src in [
            "var a: array<u32, 9>;\nfor (var i = lane; i < 9u; i += 64u) { a[i] = 0u; }", // not from a constant by one
            "var a: array<u32, 9>;\nfor (var i = 0u; i < n; i++) { a[i] = 0u; }", // an unknown count
            "const K = 4u;\nfor (var i = 0u; i < K; i++) { if (a[i] == 0u) { break; } }",
            "const K = 4u;\nfor (var i = 0u; i < K; i++) { i = i + 1u; }",
            "const K = 400u;\nfor (var i = 0u; i < K; i++) { a[i] = 0u; }", // more than MOST
            "var<workgroup> w: array<u32, 4>;\nfor (var i = 0u; i < 4u; i++) { w[i] = 0u; }", // no function array
        ] {
            assert!(unroll(src, &[]).contains("for (var"), "{src}");
        }
    }
}
