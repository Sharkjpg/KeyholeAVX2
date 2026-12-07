//! kbench request: what a served request costs before its prompt is read, without the model's weights
//! (only its file's header: the vocabulary, the merges, the chat template). A conversation of Claude Code's
//! shape, in OpenAI's chat-completions form: a system message and a dozen tools, a user's task, then
//! turns of a call to Read and its result (this repository's sources, 3 KB a result), until the body
//! holds about `mb` megabytes. Each part as the server runs it: the body parsed (`Json::parse`), the
//! prompt rendered into tokens (`server::prompt`, which encodes as it renders), the same rendered text
//! encoded whole (`Tokenizer::encode`), and the kept prefix found against a context that holds all but
//! the last turn (the server's `kept`: the tokens the two have in common), with the server's own check
//! of each assistant turn against the context (`repeats::own`: the context starts with the prompt so far).

use keyhole_engine::gguf;
use keyhole_engine::json::{object, Json};
use keyhole_engine::server::{prompt, Format};
use keyhole_engine::tokenizer::Tokenizer;
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

pub fn request(model: &Path, sources: &Path, mb: f64) {
    let g = gguf::read(model).expect("the model file's header");
    let (t0, tok) = (Instant::now(), Tokenizer::new(&g));
    println!("the tokenizer made in {:.3} s", t0.elapsed().as_secs_f64());
    let format = Format::of(&g).expect("a chat format");
    let mut text = String::new();
    for e in std::fs::read_dir(sources).expect("the sources' folder").flatten() {
        if e.path().extension().is_some_and(|x| x == "rs") {
            text += &std::fs::read_to_string(e.path()).unwrap_or_default();
        }
    }
    let chunk = |k: usize| -> String {
        let at = (k * 3000) % text.len().saturating_sub(3100).max(1);
        let at = (at..).find(|&i| text.is_char_boundary(i)).unwrap();
        let end = (at + 3000..).find(|&i| text.is_char_boundary(i)).unwrap();
        text[at..end].to_string()
    };
    let schema = object([("type", "object".into()), ("properties", object([("file_path", object([("type", "string".into()), ("description", "The absolute path to the file to read".into())]))])), ("required", Json::Array(vec!["file_path".into()]))]);
    let tools: Vec<Json> = (0..12).map(|i| object([("type", "function".into()), ("function", object([("name", format!("Tool{i}").as_str().into()), ("description", chunk(1000 + i).chars().take(800).collect::<String>().as_str().into()), ("parameters", schema.clone())]))])).collect();
    let mut messages = vec![object([("role", "system".into()), ("content", (chunk(2000) + &chunk(2001) + &chunk(2002)).as_str().into())]), object([("role", "user".into()), ("content", "Find where the pass's commands are made and make them on a thread of their own.".into())])];
    let mut k = 0;
    let body = |messages: &[Json]| object([("model", "x".into()), ("messages", Json::Array(messages.to_vec())), ("tools", Json::Array(tools.clone()))]).to_string();
    while body(&messages).len() < (mb * 1e6) as usize {
        let call = object([("id", format!("c{k}").as_str().into()), ("type", "function".into()), ("function", object([("name", "Tool0".into()), ("arguments", format!("{{\"file_path\":\"/src/file{k}.rs\"}}").as_str().into())]))]);
        messages.push(object([("role", "assistant".into()), ("content", "".into()), ("tool_calls", Json::Array(vec![call]))]));
        messages.push(object([("role", "tool".into()), ("tool_call_id", format!("c{k}").as_str().into()), ("content", chunk(k).as_str().into())]));
        k += 1;
    }
    let (whole, before) = (body(&messages), body(&messages[..messages.len() - 2]));
    let best = |f: &mut dyn FnMut() -> usize| {
        let mut least = f64::INFINITY;
        let mut got = 0;
        for _ in 0..3 {
            let t = Instant::now();
            got = black_box(f());
            least = least.min(t.elapsed().as_secs_f64());
        }
        (1e3 * least, got)
    };
    let json = Json::parse(&whole).expect("the body");
    tok.forget(); // the timings below of a render from nothing
    let held = prompt(&tok, format, &Json::parse(&before).unwrap(), &mut |_, _| None, 0).expect("the shorter prompt").0;
    let parse = best(&mut || Json::parse(black_box(&whole)).map_or(0, |_| 1));
    let render = best(&mut || {
        tok.forget();
        prompt(&tok, format, &json, &mut |_, _| None, 0).map_or(0, |p| p.0.len())
    });
    let owned = best(&mut || {
        tok.forget();
        prompt(&tok, format, &json, &mut |before, _| black_box(held.starts_with(before)).then_some(None).flatten(), 0).map_or(0, |p| p.0.len())
    });
    let tokens = prompt(&tok, format, &json, &mut |_, _| None, 0).unwrap().0;
    let rendered = gguf::text(&g.tokens, &tokens);
    let encode = best(&mut || tok.encode(black_box(&rendered)).len());
    let kept = best(&mut || held.iter().zip(&tokens).take_while(|(a, b)| a == b).count());
    println!("a body of {} bytes, {} turns of a call and its result, rendered to {} bytes, {} tokens; the context holds {} of them", whole.len(), k, rendered.len(), render.1, kept.1);
    // Each render after one of the request before (`Tokenizer::encode_text_kept`): a turn more, an edit inside
    // the system message, a conversation shorter than the last; each against its tokens rendered from nothing.
    let mut edited = messages.clone();
    edited[0] = object([("role", "system".into()), ("content", (chunk(2000) + "An edit inside the system message." + &chunk(2001) + &chunk(2002)).as_str().into())]);
    let (edit, short) = (Json::parse(&body(&edited)).unwrap(), Json::parse(&before).unwrap());
    let render_of = |j: &Json| prompt(&tok, format, j, &mut |_, _| None, 0).unwrap().0;
    let mut kept_ms = [f64::INFINITY; 3];
    for _ in 0..3 {
        for (i, (from, to)) in [(&short, &json), (&json, &edit), (&json, &short)].into_iter().enumerate() {
            tok.forget();
            let cold = render_of(to);
            tok.forget();
            render_of(from);
            let t = Instant::now();
            let warm = render_of(to);
            kept_ms[i] = kept_ms[i].min(1e3 * t.elapsed().as_secs_f64());
            assert!(warm == cold, "case {i}: the tokens of a render after another are not those of a render from nothing");
        }
    }
    println!("rendering and encoding after the render before, the same tokens as from nothing: a turn more {:.1} ms, an edit in the system message {:.1}, a shorter conversation {:.1}", kept_ms[0], kept_ms[1], kept_ms[2]);
    let per = |ms: f64| ms * 250_000.0 / render.1 as f64;
    println!("ms (at 250,000 tokens): parsing the body {:.1} ({:.1}), rendering and encoding {:.1} ({:.1}), the same with the context checked at each assistant turn {:.1} ({:.1}), the rendered text encoded whole {:.1} ({:.1}), the kept prefix {:.2} ({:.2})", parse.0, per(parse.0), render.0, per(render.0), owned.0, per(owned.0), encode.0, per(encode.0), kept.0, per(kept.0));
}

/// kbench pictures N PNG...: a request of the Messages API's shape whose conversation holds N pictures (the
/// files given, in turn, each a tool's result with a line of text, each picture's base64 text its own), and what it costs before its read where the
/// server holds rows of them all (`server::picture_costs`): the body parsed, the pictures looked at by their
/// bytes, and by their base64 texts.
pub fn pictures(n: usize, files: &[String]) {
    const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let encode = |bytes: &[u8]| -> String {
        let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
        for c in bytes.chunks(3) {
            let w = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
            for i in 0..4 {
                out.push(if i <= c.len() { B64[(w >> (18 - 6 * i) & 63) as usize] as char } else { '=' });
            }
        }
        out
    };
    let texts: Vec<String> = files.iter().map(|f| encode(&std::fs::read(f).expect("a picture's file"))).collect();
    let mut messages = vec![object([("role", "user".into()), ("content", "Look at the screen after each step.".into())])];
    for k in 0..n {
        let call = object([("type", "tool_use".into()), ("id", format!("t{k}").as_str().into()), ("name", "Screenshot".into()), ("input", object([]))]);
        messages.push(object([("role", "assistant".into()), ("content", Json::Array(vec![call]))]));
        // Each picture its own text, as a session's are: line ends after the base64, which its decoding skips.
        let text = texts[k % texts.len()].clone() + &"\n".repeat(k / texts.len());
        let picture = object([("type", "image".into()), ("source", object([("type", "base64".into()), ("media_type", "image/png".into()), ("data", text.as_str().into())]))]);
        let result = object([("type", "tool_result".into()), ("tool_use_id", format!("t{k}").as_str().into()), ("content", Json::Array(vec![object([("type", "text".into()), ("text", "The screen now:".into())]), picture]))]);
        messages.push(object([("role", "user".into()), ("content", Json::Array(vec![result]))]));
    }
    let body = object([("model", "x".into()), ("max_tokens", 1000usize.into()), ("messages", Json::Array(messages))]).to_string();
    let [parsed, bytes, texts] = keyhole_engine::server::picture_costs(body.as_bytes());
    println!("a body of {:.2} MB with {n} pictures ({} files), ms, the best of three: parsed {parsed:.2}; its pictures looked at by their bytes {bytes:.2}, by their texts {texts:.2}", body.len() as f64 / 1e6, files.len());
}
