//! The chat formats of GLM-4.7-Flash and NemoChonk-Nano, rendered as llama.cpp's server renders a chat request with the
//! templates llama.cpp ships for them (models/templates/GLM-4.7-Flash.jinja and mistralai-NemoChonk.jinja), part by part:
//! the template's own text, whose special tokens are tokens, and the request's own text, whose are not, each part
//! tokenized alone (tools/server: tokenize_chat_prompt). `tests` hold both renderers to llama.cpp's on the requests of
//! engine/fixtures/lite-chat.json (`python -I lab/chatcases.py`). Also the replies read back: thinking, text and tool calls.

use crate::json::{object, Json};
use crate::tokenizer::Tokenizer;

/// A part of a rendered prompt: the template's text (`input` false) or the request's own (`input` true).
#[derive(Debug, Clone, PartialEq)]
pub struct Part {
    pub text: String,
    pub input: bool,
}

/// The two formats.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Family {
    Glm,
    Nemo,
}

/// A message's content: a string, or the texts of its text parts.
#[derive(Debug, Clone)]
pub enum Content {
    Text(String),
    Parts(Vec<String>),
}

impl Content {
    /// GLM's visible_text: the string, or its parts one after another.
    fn joined(&self) -> String {
        match self {
            Content::Text(s) => s.clone(),
            Content::Parts(p) => p.concat(),
        }
    }
}

/// A tool call of an assistant message: its arguments as the object they parse to (or the string, where they do not).
#[derive(Debug, Clone)]
pub struct Call {
    pub id: String,
    pub name: String,
    pub args: Json,
}

#[derive(Debug, Clone)]
pub struct Msg {
    pub role: String,
    pub content: Content,
    pub reasoning: Option<String>,
    pub calls: Vec<Call>,
    pub call_id: Option<String>,
}

/// A chat request, as the templates read it.
#[derive(Debug, Clone)]
pub struct Request {
    pub messages: Vec<Msg>,
    pub tools: Vec<Json>,
    pub add_generation_prompt: bool,
    pub enable_thinking: bool,
    /// NemoChonk's reasoning_effort (low, high or max) where the request gives one.
    pub reasoning_effort: Option<String>,
    /// GLM's clear_thinking where the request gives one (false: earlier turns keep their thinking).
    pub clear_thinking: Option<bool>,
}

/// The request of an OpenAI chat-completions body: `messages`, `tools`, and the template's arguments as llama.cpp's
/// server takes them (`chat_template_kwargs`, with `enable_thinking`, `reasoning_effort`, `clear_thinking`; a top-level
/// `reasoning_effort` too). `kwargs` and `add_generation_prompt` at the top are the fixture's.
pub fn parse(body: &Json) -> Result<Request, String> {
    let Some(Json::Array(list)) = body.get("messages") else { return Err("the request has no messages".into()) };
    let mut messages = vec![];
    for m in list {
        let role = m.get("role").and_then(Json::str).ok_or("a message has no role")?.to_string();
        let content = match m.get("content") {
            None | Some(Json::Null) => Content::Text(String::new()),
            Some(Json::String(s)) => Content::Text(s.clone()),
            Some(Json::Array(parts)) => {
                let mut texts = vec![];
                for p in parts {
                    match p.get("type").and_then(Json::str) {
                        Some("text") => texts.push(p.get("text").and_then(Json::str).unwrap_or("").to_string()),
                        Some(other) => return Err(format!("a message's content part of type {other}: these models are served text only")),
                        None => return Err("a content part has no type".into()),
                    }
                }
                Content::Parts(texts)
            }
            Some(_) => return Err("a message's content is neither a string nor a list of parts".into()),
        };
        let reasoning = m.get("reasoning_content").and_then(Json::str).filter(|s| !s.is_empty()).map(str::to_string);
        let mut calls = vec![];
        if let Some(Json::Array(tc)) = m.get("tool_calls") {
            for c in tc {
                let f = c.get("function").ok_or("a tool call has no function")?;
                let name = f.get("name").and_then(Json::str).ok_or("a tool call has no name")?.to_string();
                let args = match f.get("arguments") {
                    Some(Json::String(s)) => Json::parse(s).unwrap_or_else(|_| Json::String(s.clone())),
                    Some(other) => other.clone(),
                    None => Json::Object(vec![]),
                };
                calls.push(Call { id: c.get("id").and_then(Json::str).unwrap_or("").to_string(), name, args });
            }
        }
        let call_id = m.get("tool_call_id").and_then(Json::str).map(str::to_string);
        messages.push(Msg { role, content, reasoning, calls, call_id });
    }
    let mut tools = vec![];
    if let Some(Json::Array(ts)) = body.get("tools") {
        for t in ts {
            let f = t.get("function").ok_or("a tool has no function")?;
            let name = f.get("name").and_then(Json::str).ok_or("a tool has no name")?;
            let description = f.get("description").and_then(Json::str).unwrap_or("");
            let parameters = f.get("parameters").cloned().unwrap_or(Json::Object(vec![]));
            tools.push(object([("type", "function".into()), ("function", object([("name", name.into()), ("description", description.into()), ("parameters", parameters)]))]));
        }
    }
    let kwargs = body.get("chat_template_kwargs").or_else(|| body.get("kwargs"));
    let kw = |k: &str| kwargs.and_then(|o| o.get(k));
    let enable_thinking = kw("enable_thinking").or_else(|| body.get("enable_thinking")).map_or(true, Json::truthy);
    let reasoning_effort = kw("reasoning_effort").or_else(|| body.get("reasoning_effort")).and_then(Json::str).map(str::to_string);
    let clear_thinking = kw("clear_thinking").map(Json::truthy);
    let add_generation_prompt = body.get("add_generation_prompt").map_or(true, Json::truthy);
    Ok(Request { messages, tools, add_generation_prompt, enable_thinking, reasoning_effort, clear_thinking })
}

/// The parts as llama.cpp's prompt keeps them: a run of one kind joins the part before it, and a run of the other kind
/// is a part of its own even when empty (a template's '' before the request's text).
#[derive(Default)]
struct Out(Vec<Part>);

impl Out {
    fn put(&mut self, text: &str, input: bool) {
        match self.0.last_mut() {
            Some(p) if p.input == input => p.text.push_str(text),
            _ => self.0.push(Part { text: text.to_string(), input }),
        }
    }
    fn t(&mut self, text: &str) {
        self.put(text, false)
    }
    fn i(&mut self, text: &str) {
        self.put(text, true)
    }
}

/// Python's str.strip(): whitespace off both ends.
fn strip(s: &str) -> &str {
    s.trim_matches(char::is_whitespace)
}

const GLM_TOOLS_HEAD: &str = "<|system|>\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
const GLM_TOOLS_TAIL: &str = "</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value><arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call>";

/// GLM-4.7-Flash's prompt.
pub fn glm(r: &Request) -> Result<Vec<Part>, String> {
    let mut o = Out::default();
    o.t("[gMASK]<sop>");
    if !r.tools.is_empty() {
        o.t(GLM_TOOLS_HEAD);
        for t in &r.tools {
            o.i(&t.spaced());
            o.t("\n");
        }
        o.t(GLM_TOOLS_TAIL);
    }
    let last_user = r.messages.iter().rposition(|m| m.role == "user").map_or(-1, |i| i as isize);
    for (idx, m) in r.messages.iter().enumerate() {
        match m.role.as_str() {
            "user" => {
                o.t("<|user|>");
                o.i(&m.content.joined());
            }
            "assistant" => {
                o.t("<|assistant|>");
                let mut content = m.content.joined();
                let mut reasoning = String::new();
                match &m.reasoning {
                    Some(rc) => reasoning = rc.clone(),
                    None => {
                        if content.contains("</think>") {
                            let before = content.split("</think>").next().unwrap().trim_end_matches('\n');
                            reasoning = before.rsplit("<think>").next().unwrap().trim_start_matches('\n').to_string();
                            content = content.rsplit("</think>").next().unwrap().trim_start_matches('\n').to_string();
                        }
                    }
                }
                if (r.clear_thinking == Some(false) || idx as isize > last_user) && !reasoning.is_empty() {
                    o.t("<think>");
                    o.i(strip(&reasoning));
                    o.t("</think>");
                } else {
                    o.t("</think>");
                }
                if !strip(&content).is_empty() {
                    o.i(strip(&content));
                }
                for c in &m.calls {
                    o.t("<tool_call>");
                    o.i(&c.name);
                    let Json::Object(args) = &c.args else { return Err("GLM's template reads a tool call's arguments as an object".into()) };
                    for (k, v) in args {
                        o.t(&format!("<arg_key>{k}</arg_key><arg_value>"));
                        match v {
                            Json::String(s) => o.i(s),
                            Json::Array(_) | Json::Object(_) => o.i(&v.spaced()),
                            _ => o.t(&v.spaced()),
                        }
                        o.t("</arg_value>");
                    }
                    o.t("</tool_call>");
                }
            }
            "tool" => match &m.content {
                Content::Text(s) => {
                    if idx == 0 || r.messages[idx - 1].role != "tool" {
                        o.t("<|observation|>");
                    }
                    o.t("<tool_response>");
                    o.i(s);
                    o.t("</tool_response>");
                }
                Content::Parts(ps) => {
                    o.t("<|observation|>");
                    for p in ps {
                        o.t("\n<tool_response>");
                        o.i(p);
                        o.t("</tool_response>");
                    }
                }
            },
            "system" => {
                o.t("<|system|>");
                o.i(&m.content.joined());
            }
            _ => {}
        }
    }
    if r.add_generation_prompt {
        o.t(if r.enable_thinking { "<|assistant|><think>" } else { "<|assistant|></think>" });
    }
    Ok(o.0)
}

/// NemoChonk's macro content(message, state): `text` is state.text.
fn nemo_content(o: &mut Out, m: &Msg, text: &mut bool) -> Result<(), String> {
    let mut sep = if *text { "\n\n" } else { "" };
    match &m.content {
        Content::Text(s) if !s.is_empty() => {
            o.t(sep);
            o.i(s);
            *text = true;
        }
        Content::Text(_) => {}
        Content::Parts(ps) => {
            for p in ps {
                if !p.is_empty() {
                    o.t(sep);
                    o.i(p);
                    sep = "";
                    *text = true;
                }
            }
        }
    }
    Ok(())
}

/// NemoChonk-Nano's prompt (BOS written as `<s>`, as the server's template sees it).
pub fn nemo(r: &Request) -> Result<Vec<Part>, String> {
    let mut o = Out::default();
    o.t("<s>");
    let (mut first_user, mut text) = (true, false);
    let mut calls: Vec<Call> = vec![];
    let mut results: Vec<&Msg> = vec![];
    let ms = &r.messages;
    for (idx, m) in ms.iter().enumerate() {
        let first = idx == 0 || ms[idx - 1].role != m.role;
        let last = idx + 1 == ms.len() || ms[idx + 1].role != m.role;
        if first || m.role == "system" {
            text = false;
        }
        match m.role.as_str() {
            "system" => {
                o.t("[SYSTEM_PROMPT]");
                nemo_content(&mut o, m, &mut text)?;
                o.t("[/SYSTEM_PROMPT]");
            }
            "user" => {
                if first_user {
                    first_user = false;
                    if !r.tools.is_empty() {
                        let specs: Vec<String> = r.tools.iter().map(Json::spaced).collect();
                        o.t(&format!("[AVAILABLE_TOOLS][{}][/AVAILABLE_TOOLS]", specs.join(", ")));
                    }
                    let effort = r.reasoning_effort.as_deref().filter(|e| !e.is_empty());
                    if let Some(e) = effort {
                        if !["low", "high", "max"].contains(&e) {
                            return Err("reasoning_effort must be low, high or max".into());
                        }
                    }
                    let settings = object([("reasoning_effort", effort.unwrap_or("high").into())]).spaced();
                    o.t("[MODEL_SETTINGS]");
                    o.put(&settings, effort.is_some());
                    o.t("[/MODEL_SETTINGS]");
                }
                if first {
                    o.t("[INST]");
                }
                nemo_content(&mut o, m, &mut text)?;
                if last {
                    o.t("[/INST]");
                }
            }
            "assistant" => {
                if let Some(rc) = &m.reasoning {
                    o.t("[THINK]");
                    o.i(rc);
                    o.t("[/THINK]");
                    text = false;
                }
                nemo_content(&mut o, m, &mut text)?;
                if first {
                    calls.clear();
                }
                calls.extend(m.calls.iter().cloned());
                if last {
                    for c in &calls {
                        o.t("[TOOL_CALLS]");
                        o.i(&c.name);
                        o.t("[ARGS]");
                        o.i(&match &c.args {
                            Json::String(s) => s.clone(),
                            a => a.spaced(),
                        });
                    }
                    o.t("</s>");
                }
            }
            "tool" => {
                results.push(m);
                if last {
                    let ids: Vec<&str> = calls.iter().map(|c| c.id.as_str()).collect();
                    let mut put = |o: &mut Out, res: &Msg| -> Result<(), String> {
                        o.t("[TOOL_RESULTS]");
                        nemo_content(o, res, &mut false)?;
                        o.t("[/TOOL_RESULTS]");
                        Ok(())
                    };
                    for id in ids.iter().filter(|id| !id.is_empty()) {
                        for res in results.iter().filter(|res| res.call_id.as_deref() == Some(id)) {
                            put(&mut o, res)?;
                        }
                    }
                    for res in results.iter().filter(|res| res.call_id.as_deref().map_or(true, |c| c.is_empty() || !ids.contains(&c))) {
                        put(&mut o, res)?;
                    }
                    results.clear();
                    calls.clear();
                }
            }
            other => return Err(format!("Unsupported role: {other}")),
        }
    }
    Ok(o.0)
}

/// The prompt of a request in a family's format.
pub fn render(f: Family, r: &Request) -> Result<Vec<Part>, String> {
    match f {
        Family::Glm => glm(r),
        Family::Nemo => nemo(r),
    }
}

/// The prompt's tokens, as the server makes them: each part alone, the template's with its special tokens, the request's
/// as text.
pub fn tokens(tok: &Tokenizer, parts: &[Part]) -> Vec<u32> {
    let mut out = vec![];
    for p in parts {
        out.extend(if p.input { tok.encode_text(&p.text) } else { tok.encode(&p.text) });
    }
    out
}

/// A reply read back: its thinking, its text and its tool calls (name, arguments as JSON text).
#[derive(Debug, Default, PartialEq)]
pub struct Reply {
    pub reasoning: String,
    pub content: String,
    pub calls: Vec<(String, String)>,
}

/// The reply in `text` of a family's model, the prompt having opened thinking (`thinking`: GLM's `<think>` at the
/// prompt's end; NemoChonk opens it itself with [THINK]).
pub fn read_reply(f: Family, text: &str, thinking: bool) -> Reply {
    let mut r = Reply::default();
    let rest = match f {
        Family::Glm if thinking => match text.split_once("</think>") {
            Some((think, after)) => {
                r.reasoning = strip(think).to_string();
                after
            }
            None => {
                r.reasoning = strip(text).to_string();
                ""
            }
        },
        Family::Glm => text,
        Family::Nemo => match text.strip_prefix("[THINK]") {
            Some(t) => match t.split_once("[/THINK]") {
                Some((think, after)) => {
                    r.reasoning = think.to_string();
                    after
                }
                None => {
                    r.reasoning = t.to_string();
                    ""
                }
            },
            None => text,
        },
    };
    match f {
        Family::Glm => {
            let mut s = rest;
            let mut content = String::new();
            while let Some(at) = s.find("<tool_call>") {
                content.push_str(&s[..at]);
                let body = &s[at + "<tool_call>".len()..];
                let (call, after) = body.split_once("</tool_call>").unwrap_or((body, ""));
                let (name, mut args_text) = call.split_once("<arg_key>").map_or((call, ""), |(n, a)| (n, a));
                let mut args = vec![];
                while !args_text.is_empty() {
                    let (k, after_k) = args_text.split_once("</arg_key>").unwrap_or((args_text, ""));
                    let v_text = after_k.strip_prefix("<arg_value>").unwrap_or(after_k);
                    let (v, after_v) = v_text.split_once("</arg_value>").unwrap_or((v_text, ""));
                    let value = match Json::parse(v) {
                        Ok(j) if !matches!(j, Json::String(_)) => j,
                        _ => Json::String(v.to_string()),
                    };
                    args.push((k.to_string(), value));
                    args_text = after_v.strip_prefix("<arg_key>").unwrap_or("");
                }
                r.calls.push((strip(name).to_string(), Json::Object(args).to_string()));
                s = after;
            }
            content.push_str(s);
            r.content = strip(&content).to_string();
        }
        Family::Nemo => {
            let mut parts = rest.split("[TOOL_CALLS]");
            r.content = parts.next().unwrap_or("").to_string();
            for call in parts {
                let (name, args) = call.split_once("[ARGS]").unwrap_or((call, "{}"));
                let args = Json::parse(args.trim()).map_or_else(|_| args.to_string(), |j| j.to_string());
                r.calls.push((name.to_string(), args));
            }
        }
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parts_of(j: &Json) -> Vec<Part> {
        let Json::Array(ps) = j else { panic!("{j:?}") };
        ps.iter()
            .map(|p| {
                let Json::Array(two) = p else { panic!() };
                Part { text: two[0].str().unwrap().to_string(), input: two[1].number() == Some(1.0) }
            })
            .collect()
    }

    /// Every request of the fixture renders, for both models, into the parts llama.cpp's server code makes of it.
    #[test]
    fn renders_as_llama_cpps_server() {
        let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures/lite-chat.json")).unwrap();
        let Json::Array(rows) = Json::parse(&text).unwrap() else { panic!() };
        for (i, row) in rows.iter().enumerate() {
            let r = parse(row).unwrap();
            assert_eq!(glm(&r).unwrap(), parts_of(row.get("glm").unwrap()), "GLM, request {i}");
            assert_eq!(nemo(&r).unwrap(), parts_of(row.get("nemo").unwrap()), "NemoChonk, request {i}");
        }
        assert!(rows.len() >= 20);
    }

    #[test]
    fn replies_read_back() {
        let g = read_reply(Family::Glm, "\nLet me check.\n</think>\nOn it.<tool_call>get_weather<arg_key>city</arg_key><arg_value>Fort Myers</arg_value><arg_key>days</arg_key><arg_value>3</arg_value></tool_call>", true);
        assert_eq!(g.reasoning, "Let me check.");
        assert_eq!(g.content, "On it.");
        assert_eq!(g.calls, vec![("get_weather".to_string(), r#"{"city":"Fort Myers","days":3}"#.to_string())]);
        let n = read_reply(Family::Nemo, "[THINK]hmm[/THINK]Sure.[TOOL_CALLS]search[ARGS]{\"q\": \"x\"}", true);
        assert_eq!(n, Reply { reasoning: "hmm".into(), content: "Sure.".into(), calls: vec![("search".into(), r#"{"q":"x"}"#.into())] });
        assert_eq!(read_reply(Family::Nemo, "Plain.", true).content, "Plain.");
    }
}
