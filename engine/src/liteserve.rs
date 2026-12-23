//! `engine lite serve MODEL.gguf`: an OpenAI-compatible chat server for the lite paths, GLM-4.7-Flash (`glm4lite`) and
//! NemoChonk-Nano (`nemochonk`), on 127.0.0.1 by default.
//!
//!   engine lite serve MODEL.gguf [--host H] [--port P] [--ctx N] [--drafts N] [--mtp [--mtp-file MTP.gguf]]
//!                                [--gpu | --soft-gpu | --gpu-order] [--vram GB] [--ram GB] [--alias NAME]
//!   engine lite prompt MODEL.gguf REQUESTS.json
//!       The prompt tokens the server makes of each chat request in REQUESTS.json (a JSON array), one JSON line a
//!       request: what `python -I lab/chatcases.py` holds against llama.cpp's server code.
//!
//! GET /health, GET /v1/models, POST /v1/chat/completions (streamed as server-sent events with `"stream": true`).
//! The prompt is the model's chat format as llama.cpp's server renders it (`litechat`), the text is written greedily
//! (the largest logit, a tie to the lower token: `temperature` and the other sampling settings are not used), with
//! drafts copied from the context (`copydraft`, `--drafts` a pass, default 8; 0 none) or, with `--mtp`, from the model's
//! own MTP block (`--mtp-file` for NemoChonk's when it is a file of its own; default 3 a pass), which change how many passes a
//! text takes and never the text. A request that begins as the last one did reuses the positions they share: GLM's
//! cache is cut back to them, NemoChonk's state taken back from where the last prompt ended. Between requests the
//! experts move between VRAM, RAM and the drive by how often they were picked (`litegpu::Placement::place`).
//!
//! The reply's thinking is `reasoning_content` and its tool calls `tool_calls`, read back as `litechat::read_reply`.
//! One request is answered at a time; the others wait for it.

use crate::copydraft::{self, Drafted};
use crate::glm4lite::Glm;
use crate::gguf;
use crate::json::{object, Json};
use crate::litechat::{self, Family};
use crate::litegpu::Placement;
use crate::nemochonk::{Nemo, State};
use crate::tokenizer::Tokenizer;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// The largest request body taken: a conversation of text, tools and results.
const MOST_BODY: usize = 32 << 20;

fn bad(what: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, what.into())
}

/// The model behind the server, with what it holds of the last request.
pub enum Lite {
    Glm(Glm),
    Nemo { m: Nemo, at_prompt: Option<(usize, State)> },
}

impl Lite {
    pub fn family(&self) -> Family {
        match self {
            Lite::Glm(_) => Family::Glm,
            Lite::Nemo { .. } => Family::Nemo,
        }
    }

    /// Ready to run `prompt` after `held` (the tokens the model has run): the positions they share kept where the model
    /// can keep them. Gives how many of the prompt's tokens it holds already (never all: the last is run for its logits).
    fn take(&mut self, held: &[u32], prompt: &[u32]) -> usize {
        let shared = held.iter().zip(prompt).take_while(|(a, b)| a == b).count().min(prompt.len() - 1);
        match self {
            Lite::Glm(m) => {
                m.back(shared);
                shared
            }
            Lite::Nemo { m, at_prompt } => {
                if shared == held.len() && shared > 0 {
                    return shared;
                }
                match at_prompt.take() {
                    Some((n, s)) if n <= shared && n > 0 => {
                        m.restore(s.clone());
                        *at_prompt = Some((n, s));
                        n
                    }
                    _ => {
                        m.reset();
                        0
                    }
                }
            }
        }
    }

    /// Writes after `prompt` (of which `from` tokens are run already).
    fn write(&mut self, prompt: &[u32], from: usize, count: usize, drafts: usize, on: &mut dyn FnMut(u32) -> bool) -> (copydraft::Written, usize) {
        match self {
            Lite::Glm(m) => write_from(m, prompt, from, count, drafts, on),
            Lite::Nemo { m, at_prompt } => {
                // The state where the prompt ends is kept for the next request, which most often begins with it.
                if from < prompt.len() - 1 {
                    m.run(&prompt[from..prompt.len() - 1]);
                }
                *at_prompt = Some((prompt.len() - 1, m.snapshot()));
                write_from(m, prompt, prompt.len() - 1, count, drafts, on)
            }
        }
    }

    fn placement(&mut self, ram: usize, prod: crate::litegpu::Products) -> Placement {
        match self {
            Lite::Glm(m) => m.use_products(prod, ram),
            Lite::Nemo { m, .. } => m.use_products(prod, ram),
        }
    }

    /// The tiers planned again by the picks so far, the experts moved: the moves made.
    fn move_experts(&mut self, p: &mut Placement, ram: usize) -> usize {
        let (counts, prod) = match self {
            Lite::Glm(m) => (m.counts.clone(), m.prod.clone()),
            Lite::Nemo { m, .. } => (m.counts.clone(), m.prod.clone()),
        };
        p.counts = counts;
        p.place(prod.gpu(), ram)
    }
}

/// `copydraft::write_each` with the prompt's first `from` tokens run already.
fn write_from<M: Drafted>(m: &mut M, prompt: &[u32], from: usize, count: usize, drafts: usize, on: &mut dyn FnMut(u32) -> bool) -> (copydraft::Written, usize) {
    // write_each runs what it is given as the prompt; the context it copies from is the whole prompt all the same.
    struct Ahead<'a, M: Drafted> {
        m: &'a mut M,
        skip: usize,
    }
    impl<M: Drafted> Drafted for Ahead<'_, M> {
        type Mark = M::Mark;
        fn mark(&self) -> M::Mark {
            self.m.mark()
        }
        fn keep(&mut self, mark: M::Mark, kept: &[u32]) {
            self.m.keep(mark, kept)
        }
        fn run(&mut self, tokens: &[u32]) -> Vec<Vec<f32>> {
            let skip = std::mem::take(&mut self.skip);
            self.m.run(&tokens[skip..])
        }
        fn propose(&mut self, context: &[u32], most: usize) -> Option<Vec<u32>> {
            self.m.propose(context, most)
        }
    }
    copydraft::write_each(&mut Ahead { m, skip: from }, prompt, count, drafts, false, on)
}

/// What the server holds.
struct Served {
    model: Lite,
    g: gguf::Gguf,
    tok: Tokenizer,
    specials: Vec<bool>,
    stops: Vec<u32>,
    held: Vec<u32>,
    ctx: usize,
    drafts: usize,
    name: String,
    placement: Placement,
    ram: usize,
}

pub fn command(args: &[String]) -> io::Result<()> {
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let num = |name: &str, default: usize| -> io::Result<usize> { flag(name).map_or(Ok(default), |v| v.parse().map_err(|e| bad(format!("{name} {v}: {e}")))) };
    match args.get(1).map(String::as_str) {
        Some("serve") if args.len() >= 3 => {
            let default = if args.iter().any(|a| a == "--mtp") { 3 } else { 8 };
            let mut s = open(Path::new(&args[2]), args, num("--ctx", 16384)?, num("--drafts", default)?)?;
            let addr = format!("{}:{}", flag("--host").unwrap_or_else(|| "127.0.0.1".into()), num("--port", 8080)?);
            if let Some(a) = flag("--alias") {
                s.name = a;
            }
            let listener = TcpListener::bind(&addr)?;
            eprintln!("serving {} on http://{addr} (POST /v1/chat/completions), context {} tokens, {} drafts a pass", s.name, s.ctx, s.drafts);
            for conn in listener.incoming() {
                match conn {
                    Ok(c) => {
                        if let Err(e) = answer(&mut s, c) {
                            eprintln!("a connection ended: {e}");
                        }
                    }
                    Err(e) => eprintln!("accept: {e}"),
                }
            }
            Ok(())
        }
        Some("prompt") if args.len() >= 4 => {
            let g = gguf::read(Path::new(&args[2]))?;
            crate::tokenizer::check(&g).map_err(bad)?;
            let tok = Tokenizer::new(&g);
            let family = if crate::glm4lite::runs(&g) { Family::Glm } else if crate::nemochonk::runs(&g) { Family::Nemo } else { return Err(bad("neither GLM-4.7-Flash nor NemoChonk-Nano")) };
            let text = std::fs::read_to_string(&args[3])?;
            let Json::Array(reqs) = Json::parse(&text).map_err(bad)? else { return Err(bad("not a JSON array")) };
            for r in &reqs {
                let line = match litechat::parse(r).and_then(|req| prompt_tokens(&g, &tok, family, &req)) {
                    Ok(t) => object([("tokens", Json::Array(t.into_iter().map(|t| (t as usize).into()).collect()))]),
                    Err(e) => object([("error", e.into())]),
                };
                println!("{line}");
            }
            Ok(())
        }
        _ => Err(bad("usage: engine lite serve MODEL.gguf [--host H] [--port P] [--ctx N] [--drafts N] [--gpu|--soft-gpu|--gpu-order] [--vram GB] [--ram GB] [--alias NAME] | prompt MODEL.gguf REQUESTS.json")),
    }
}

/// The prompt's tokens: BOS where the vocabulary adds one (its text then left out of the template's, as llama.cpp's
/// server does), then the parts.
fn prompt_tokens(g: &gguf::Gguf, tok: &Tokenizer, f: Family, r: &litechat::Request) -> Result<Vec<u32>, String> {
    let mut parts = litechat::render(f, r)?;
    let mut out = vec![];
    if g.bools.get("tokenizer.ggml.add_bos_token") == Some(&true) {
        let bos = g.ints.get("tokenizer.ggml.bos_token_id").copied().ok_or("the vocabulary adds BOS but names none")? as u32;
        out.push(bos);
        let text = &g.tokens[bos as usize];
        if let Some(first) = parts.first_mut().filter(|p| !p.input) {
            if let Some(rest) = first.text.strip_prefix(text.as_str()) {
                first.text = rest.to_string();
            }
        }
    }
    out.extend(litechat::tokens(tok, &parts));
    Ok(out)
}

fn open(path: &Path, args: &[String], ctx: usize, drafts: usize) -> io::Result<Served> {
    let g = gguf::read(path)?;
    crate::tokenizer::check(&g).map_err(bad)?;
    let tok = Tokenizer::new(&g);
    let (prod, ram) = crate::litegpu::from_args(args).map_err(bad)?;
    let mut model = if crate::glm4lite::runs(&g) {
        Lite::Glm(Glm::from(&g).map_err(bad)?)
    } else if crate::nemochonk::runs(&g) {
        Lite::Nemo { m: Nemo::from(&g).map_err(bad)?, at_prompt: None }
    } else {
        return Err(bad("the file is neither GLM-4.7-Flash nor NemoChonk-Nano (engine lite serves those two)"));
    };
    let placement = model.placement(ram, prod);
    if args.iter().any(|a| a == "--mtp") {
        match &mut model {
            Lite::Glm(m) => m.use_mtp().map_err(bad)?,
            Lite::Nemo { m, .. } => m.use_mtp(args.iter().position(|a| a == "--mtp-file").and_then(|i| args.get(i + 1)).map(Path::new)).map_err(bad)?,
        }
        eprintln!("drafts from the model's MTP block");
    }
    crate::glm4lite::command::report(&placement);
    let mut stops: Vec<u32> = g.ints.get("tokenizer.ggml.eos_token_id").map(|&e| e as u32).into_iter().collect();
    let names: &[&str] = match model.family() {
        Family::Glm => &["<|user|>", "<|observation|>", "<|endoftext|>"],
        Family::Nemo => &["</s>"],
    };
    stops.extend(names.iter().filter_map(|n| tok.id(n)));
    let specials = g.token_types.iter().map(|&t| t == 3 || t == 4).collect();
    let name = path.file_stem().map_or("model".into(), |s| s.to_string_lossy().into_owned());
    Ok(Served { model, g, tok, specials, stops, held: vec![], ctx, drafts, name, placement, ram })
}

/// A request read: its method, path and body.
struct Asked {
    method: String,
    path: String,
    body: Vec<u8>,
}

fn read_request(r: &mut BufReader<TcpStream>) -> io::Result<Option<Asked>> {
    let mut line = String::new();
    if r.read_line(&mut line)? == 0 {
        return Ok(None);
    }
    let mut it = line.split_whitespace();
    let (method, path) = (it.next().unwrap_or("").to_string(), it.next().unwrap_or("").to_string());
    let mut length = 0usize;
    loop {
        let mut h = String::new();
        if r.read_line(&mut h)? == 0 || h == "\r\n" || h == "\n" {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                length = v.trim().parse().map_err(|_| bad("a bad Content-Length"))?;
            }
        }
    }
    if length > MOST_BODY {
        return Err(bad(format!("a body of {length} bytes, past the {MOST_BODY} taken")));
    }
    let mut body = vec![0; length];
    r.read_exact(&mut body)?;
    Ok(Some(Asked { method, path, body }))
}

fn reply(w: &mut TcpStream, status: &str, body: &Json) -> io::Result<()> {
    let text = body.to_string();
    write!(w, "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}", text.len())?;
    w.flush()
}

fn error(w: &mut TcpStream, status: &str, message: &str) -> io::Result<()> {
    reply(w, status, &object([("error", object([("message", message.into()), ("type", "invalid_request_error".into())]))]))
}

fn answer(s: &mut Served, conn: TcpStream) -> io::Result<()> {
    let mut w = conn.try_clone()?;
    let mut r = BufReader::new(conn);
    let Some(req) = read_request(&mut r)? else { return Ok(()) };
    match (req.method.as_str(), req.path.split('?').next().unwrap_or("")) {
        ("GET", "/health") => reply(&mut w, "200 OK", &object([("status", "ok".into())])),
        ("GET", "/v1/models") => reply(&mut w, "200 OK", &object([("object", "list".into()), ("data", Json::Array(vec![object([("id", s.name.as_str().into()), ("object", "model".into()), ("owned_by", "keyhole".into())])]))])),
        ("POST", "/v1/chat/completions") => {
            let body = match std::str::from_utf8(&req.body).map_err(|e| e.to_string()).and_then(|t| Json::parse(t)) {
                Ok(b) => b,
                Err(e) => return error(&mut w, "400 Bad Request", &format!("the body is not JSON: {e}")),
            };
            chat(s, &body, &mut w)
        }
        _ => error(&mut w, "404 Not Found", "the server answers GET /health, GET /v1/models and POST /v1/chat/completions"),
    }
}

fn now() -> usize {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs() as usize)
}

/// What the reply is in, token by token: thinking, text, a tool call (not streamed: sent whole at the end).
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Think,
    Text,
    Call,
}

fn chat(s: &mut Served, body: &Json, w: &mut TcpStream) -> io::Result<()> {
    let family = s.model.family();
    let req = match litechat::parse(body) {
        Ok(r) => r,
        Err(e) => return error(w, "400 Bad Request", &e),
    };
    let prompt = match prompt_tokens(&s.g, &s.tok, family, &req) {
        Ok(p) => p,
        Err(e) => return error(w, "400 Bad Request", &e),
    };
    if prompt.len() >= s.ctx {
        return error(w, "400 Bad Request", &format!("the prompt is {} tokens, and the context {} (--ctx)", prompt.len(), s.ctx));
    }
    let most = body.get("max_completion_tokens").or_else(|| body.get("max_tokens")).and_then(Json::number).map_or(usize::MAX, |n| n.max(0.0) as usize);
    let count = most.min(s.ctx - prompt.len());
    let stream = body.get("stream").is_some_and(Json::truthy);
    let stop_texts: Vec<String> = match body.get("stop") {
        Some(Json::String(t)) => vec![t.clone()],
        Some(Json::Array(v)) => v.iter().filter_map(Json::str).map(str::to_string).collect(),
        _ => vec![],
    };
    let thinking = match family {
        Family::Glm => req.enable_thinking && req.add_generation_prompt,
        Family::Nemo => false,
    };
    let id = format!("chatcmpl-{}", now());
    let created = now();
    let t0 = Instant::now();
    let held = std::mem::take(&mut s.held);
    let from = s.model.take(&held, &prompt);
    if stream {
        write!(w, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")?;
    }
    let chunk = |delta: Json, finish: Json| -> String {
        let c = object([("id", id.as_str().into()), ("object", "chat.completion.chunk".into()), ("created", created.into()), ("model", s.name.as_str().into()), ("choices", Json::Array(vec![object([("index", 0usize.into()), ("delta", delta), ("finish_reason", finish)])]))]);
        format!("data: {c}\n\n")
    };
    let mut events: Vec<String> = vec![];
    if stream {
        events.push(chunk(object([("role", "assistant".into()), ("content", Json::Null)]), Json::Null));
    }
    // The reply's bytes so far, the part of them sent, and the mode the tokens are in.
    let (mut bytes, mut sent): (Vec<u8>, usize) = (vec![], 0);
    let mut mode = if thinking { Mode::Think } else { Mode::Text };
    let (mut gone, mut hit) = (false, false);
    let mut texts: [String; 2] = Default::default(); // thinking and text so far
    let mut streamed = 0; // the text's bytes sent
    let id_of = |name: &str| s.tok.id(name);
    let (think_open, think_close, call_open, call_close) = match family {
        Family::Glm => (id_of("<think>"), id_of("</think>"), id_of("<tool_call>"), id_of("</tool_call>")),
        Family::Nemo => (id_of("[THINK]"), id_of("[/THINK]"), id_of("[TOOL_CALLS]"), None),
    };
    let mut call_text = String::new(); // the tool calls' tokens, markers and all, read back at the end
    let stops = s.stops.clone();
    let specials = s.specials.clone();
    let vocab = s.g.tokens.clone();
    let mut finish = "length";
    let mut on = |t: u32| -> bool {
        if stops.contains(&t) {
            finish = "stop";
            return false;
        }
        let text = gguf::bytes(&vocab, &[t]);
        bytes.extend(&text);
        let special = specials.get(t as usize).copied().unwrap_or(false);
        if mode == Mode::Call || Some(t) == call_open {
            call_text.push_str(&String::from_utf8_lossy(&text));
        }
        if Some(t) == think_open && mode != Mode::Call {
            mode = Mode::Think;
        } else if Some(t) == think_close && mode != Mode::Call {
            mode = Mode::Text;
        } else if Some(t) == call_open {
            mode = Mode::Call;
        } else if Some(t) == call_close && mode == Mode::Call {
            mode = Mode::Text;
            sent = bytes.len();
        }
        if !special && mode != Mode::Call {
            let valid = match std::str::from_utf8(&bytes[sent..]) {
                Ok(v) => v.len(),
                Err(e) => e.valid_up_to(),
            };
            if valid > 0 {
                let piece = String::from_utf8_lossy(&bytes[sent..sent + valid]).into_owned();
                sent += valid;
                if mode == Mode::Think {
                    texts[0].push_str(&piece);
                    if stream {
                        events.push(chunk(object([("reasoning_content", piece.into())]), Json::Null));
                    }
                } else {
                    texts[1].push_str(&piece);
                    // Text that a stop string could still begin in waits until it cannot.
                    let hold = if stop_texts.is_empty() { 0 } else { stop_texts.iter().map(|t| t.len()).max().unwrap_or(1) - 1 };
                    if let Some(at) = stop_texts.iter().filter_map(|st| texts[1].find(st.as_str())).min() {
                        if stream && at > streamed {
                            events.push(chunk(object([("content", texts[1][streamed..at].into())]), Json::Null));
                        }
                        streamed = at;
                        hit = true;
                    } else {
                        let mut upto = texts[1].len().saturating_sub(hold);
                        while !texts[1].is_char_boundary(upto) {
                            upto -= 1;
                        }
                        if stream && upto > streamed {
                            events.push(chunk(object([("content", texts[1][streamed..upto].into())]), Json::Null));
                        }
                        streamed = streamed.max(upto);
                    }
                }
            }
        } else {
            sent = bytes.len();
        }
        if hit {
            finish = "stop";
        }
        if stream && !events.is_empty() {
            let out: String = events.drain(..).collect();
            if w.write_all(out.as_bytes()).and_then(|_| w.flush()).is_err() {
                gone = true;
                return false;
            }
        }
        !hit
    };
    let (written, ran) = s.model.write(&prompt, from, count, s.drafts, &mut on);
    s.held = prompt.clone();
    s.held.extend(&written.tokens[..ran]);
    let elapsed = t0.elapsed().as_secs_f64();
    let n = written.tokens.len();
    let moves = s.model.move_experts(&mut s.placement, s.ram);
    eprintln!(
        "{} prompt tokens ({from} kept from the last request), {n} written in {elapsed:.2} s, {} passes, {} of {} drafts kept{}{}",
        prompt.len(),
        written.passes,
        written.kept,
        written.drafted,
        if moves > 0 { format!(", {moves} experts moved between tiers") } else { String::new() },
        if gone { ", the client went away" } else { "" }
    );
    if gone {
        return Ok(());
    }
    // The reply as it was streamed: the thinking and the text token by token, the tool calls read back from their tokens.
    let content = texts[1][..if hit { streamed } else { texts[1].len() }].to_string();
    let back = litechat::Reply { reasoning: texts[0].clone(), content, calls: litechat::read_reply(family, &call_text, false).calls };
    let calls: Vec<Json> = back
        .calls
        .iter()
        .enumerate()
        .map(|(i, (name, args))| object([("index", i.into()), ("id", format!("call_{i}").into()), ("type", "function".into()), ("function", object([("name", name.as_str().into()), ("arguments", args.as_str().into())]))]))
        .collect();
    if !calls.is_empty() && finish == "stop" {
        finish = "tool_calls";
    }
    let usage = object([("prompt_tokens", prompt.len().into()), ("completion_tokens", n.into()), ("total_tokens", (prompt.len() + n).into())]);
    let timings = object([("prompt_n", (prompt.len() - from).into()), ("cache_n", from.into()), ("predicted_n", n.into()), ("seconds", Json::Number(format!("{elapsed:.3}"))), ("passes", written.passes.into()), ("drafted", written.drafted.into()), ("kept", written.kept.into())]);
    if stream {
        let mut out = String::new();
        if !hit && streamed < texts[1].len() {
            out.push_str(&chunk(object([("content", texts[1][streamed..].into())]), Json::Null));
        }
        if !calls.is_empty() {
            out.push_str(&chunk(object([("tool_calls", Json::Array(calls))]), Json::Null));
        }
        let last = object([("id", id.as_str().into()), ("object", "chat.completion.chunk".into()), ("created", created.into()), ("model", s.name.as_str().into()), ("choices", Json::Array(vec![object([("index", 0usize.into()), ("delta", object([])), ("finish_reason", finish.into())])])), ("usage", usage), ("timings", timings)]);
        out.push_str(&format!("data: {last}\n\ndata: [DONE]\n\n"));
        w.write_all(out.as_bytes())?;
        return w.flush();
    }
    let mut message = vec![("role".to_string(), Json::from("assistant")), ("content".to_string(), Json::from(back.content.clone()))];
    if !back.reasoning.is_empty() {
        message.push(("reasoning_content".into(), back.reasoning.into()));
    }
    if !calls.is_empty() {
        message.push(("tool_calls".into(), Json::Array(calls)));
    }
    let answer = object([
        ("id", id.as_str().into()),
        ("object", "chat.completion".into()),
        ("created", created.into()),
        ("model", s.name.as_str().into()),
        ("choices", Json::Array(vec![object([("index", 0usize.into()), ("message", Json::Object(message)), ("finish_reason", finish.into())])])),
        ("usage", usage),
        ("timings", timings),
    ]);
    reply(w, "200 OK", &answer)
}
