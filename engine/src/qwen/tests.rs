use super::template::trim;
use super::*;
use crate::server::conversation::{Event, Tool};
use crate::json::Json;

// Special tokens get small numbers here; text tokens are 100.
const THINK: u32 = 1;
const END_THINK: u32 = 2;
const CALL: u32 = 3;
const END_CALL: u32 = 4;
const END: u32 = 5;

fn tools() -> Vec<Tool> {
    let schema = Json::parse(r#"{"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}, "flag": {"type": "boolean"},
            "any": {}, "both": {"type": ["string", "number"]}, "meta": {"anyOf": [{"type": "object"}, {"type": "null"}]}}}"#).unwrap();
    vec![Tool { name: "Read".into(), description: String::new(), parameters: schema }]
}

/// The events of a reply given as text pieces and special tokens, joined where they are of one kind.
fn read(thinking: bool, tokens: &[(u32, &str)]) -> Vec<Event> {
    let mut r = Reader::with([THINK, END_THINK, CALL, END_CALL, END], &tools(), thinking);
    let mut out: Vec<Event> = vec![];
    for &(id, text) in tokens {
        for e in r.push(id, text.as_bytes(), id == END) {
            match (out.last_mut(), e) {
                (Some(Event::Reasoning(a)), Event::Reasoning(b)) | (Some(Event::Content(a)), Event::Content(b)) | (Some(Event::Arguments(a)), Event::Arguments(b)) => *a += &b,
                (_, e) => out.push(e),
            }
        }
    }
    out
}

fn t(s: &str) -> (u32, &str) {
    (100, s)
}

#[test]
fn reasoning_then_answer() {
    let got = read(true, &[t("The user"), t(" greets.\n"), t("\n"), (END_THINK, ""), t("\n\n"), t("Hello"), t("!  "), t("\n"), t("Bye."), (END, "")]);
    assert_eq!(got, [Event::Reasoning("The user greets.\n".into()), Event::Content("Hello!  \nBye.".into())]);
    // Reasoning off: the answer from the first token. Leading whitespace is dropped, trailing kept at the end.
    assert_eq!(read(false, &[t("\n Hi"), t(" "), (END, "")]), [Event::Content("Hi ".into())]);
}

#[test]
fn calls_with_typed_arguments() {
    let got = read(true, &[
        t("Read it."), (END_THINK, ""), t("\n\nReading.\n\n"), (CALL, ""), t("\n<function=Re"), t("ad>\n<parameter=path>\nC:/a b.txt\n</param"), t("eter>\n"),
        t("<parameter=limit>\n20\n</parameter>\n<parameter=flag>\ntrue\n</parameter>\n<parameter=any>\n[1, \"x\"]\n</parameter>\n"),
        t("<parameter=both>\n12\n</parameter>\n<parameter=meta>\nnot json\n</parameter>\n<parameter=extra>\n{\"k\": 1}\n</parameter>\n</function>\n"), (END_CALL, ""),
        t("\n"), (CALL, ""), t("\n<function=Read>\n</function>\n"), (END_CALL, ""), (END, ""),
    ]);
    let first = r#"{"path":"C:/a b.txt","limit":20,"flag":true,"any":[1,"x"],"both":12,"meta":"not json","extra":{"k":1}}"#;
    assert_eq!(got, [Event::Reasoning("Read it.".into()), Event::Content("Reading.".into()), Event::Call("Read".into()), Event::Arguments(first.into()),
                     Event::Call("Read".into()), Event::Arguments("{}".into())]);
    // A string parameter keeps text that reads as JSON, and its value may hold newlines and tags.
    let got = read(false, &[(CALL, ""), t("\n<function=Read>\n<parameter=path>\n12\n</parameter>\n"), t("<parameter=any>\nline 1\n<b>\n</parameter> x\nline 3\n</parameter>\n</function>\n"), (END_CALL, ""), (END, "")]);
    assert_eq!(got, [Event::Call("Read".into()), Event::Arguments(r#"{"path":"12","any":"line 1\n<b>\n</parameter> x\nline 3"}"#.into())]);
}

#[test]
fn a_call_from_the_reasoning_without_its_closing_tags() {
    // llama.cpp ends the reasoning at <tool_call> too. The end of the call counts as the newline after
    // </parameter>, and a call with every parameter complete is closed without </function>.
    let got = read(true, &[t("Must read.\n"), (CALL, ""), t("\n<function=Read>\n<parameter=limit>\n5\n</parameter>"), (END_CALL, ""), t("\nDone."), (END, "")]);
    assert_eq!(got, [Event::Reasoning("Must read.".into()), Event::Call("Read".into()), Event::Arguments(r#"{"limit":5}"#.into()), Event::Content("Done.".into())]);
}

#[test]
fn cut_anywhere() {
    // A reply cut off (the caller stops pushing) has given out only what is complete, but for a string
    // that goes out as it comes: never half of any other value.
    let whole: &[(u32, &str)] = &[t("Hm."), (END_THINK, ""), t("Ok."), (CALL, ""), t("\n<function=Read>\n<parameter=path>\na\n</parameter>\n<parameter=limit>\n3"), t("\n</parameter>\n</function>\n"), (END_CALL, "")];
    let want: [&[Event]; 7] = [
        &[],
        &[Event::Reasoning("Hm.".into())],
        &[Event::Reasoning("Hm.".into())],
        &[Event::Reasoning("Hm.".into()), Event::Content("Ok.".into())],
        &[Event::Reasoning("Hm.".into()), Event::Content("Ok.".into())],
        &[Event::Reasoning("Hm.".into()), Event::Content("Ok.".into()), Event::Call("Read".into()), Event::Arguments(r#"{"path":"a""#.into())],
        &[Event::Reasoning("Hm.".into()), Event::Content("Ok.".into()), Event::Call("Read".into()), Event::Arguments(r#"{"path":"a","limit":3"#.into())],
    ];
    for (n, want) in want.iter().enumerate() {
        assert_eq!(read(true, &whole[..n]), *want, "cut after {n} tokens");
    }
    // The call's closing brace waits for its block's end: a closer after its `</function>` would make it a call that
    // is not to run (`a_value_that_quotes_a_closer_and_a_tag_is_not_run`).
    let closed = [Event::Reasoning("Hm.".into()), Event::Content("Ok.".into()), Event::Call("Read".into()), Event::Arguments(r#"{"path":"a","limit":3}"#.into())];
    assert_eq!(read(true, whole), closed, "and </tool_call> after </function> closes it");
    // Ended by the end of the turn inside a value: a number is not given out, a string is left open.
    assert_eq!(read(false, &[(CALL, ""), t("\n<function=Read>\n<parameter=limit>\n12"), (END, "")]), [Event::Call("Read".into())]);
    assert_eq!(read(false, &[(CALL, ""), t("\n<function=Read>\n<parameter=path>\nab"), (END, "")]), [Event::Call("Read".into()), Event::Arguments(r#"{"path":"ab"#.into())]);
}

#[test]
fn a_string_goes_out_as_it_comes() {
    // Fed a character at a time: each piece as soon as it cannot be the start of the value's end.
    let text = "\n<function=Read>\n<parameter=path>\nA \"q\" \\ b\n</parameter> x\nC\n</parameter>\n<parameter=limit>\n3\n</parameter>\n</function>\n";
    let mut r = Reader::with([THINK, END_THINK, CALL, END_CALL, END], &tools(), false);
    let mut pieces = r.push(CALL, b"", false);
    for c in text.chars() {
        pieces.extend(r.push(100, c.to_string().as_bytes(), false));
    }
    pieces.extend(r.push(END_CALL, b"", false));
    let a = |s: &str| Event::Arguments(s.into());
    let want = [Event::Call("Read".into()), a(r#"{"path":""#), a("A"), a(" "), a(r#"\""#), a("q"), a(r#"\""#), a(" "), a(r"\\"), a(" "), a("b"), a(r"\n</parameter> "), a("x"), a(r"\nC"), a(r#"""#), a(r#","limit":3"#), a("}")];
    assert_eq!(pieces, want);
    // Together, the member that goes out whole when the call comes in one piece.
    let whole = read(false, &[(CALL, ""), t(text), (END_CALL, "")]);
    assert_eq!(whole, [Event::Call("Read".into()), a(r#"{"path":"A \"q\" \\ b\n</parameter> x\nC","limit":3}"#)]);
    // The newline after the tag may come alone, and the value may be empty; a value at the call's end needs no last newline.
    let got = read(false, &[(CALL, ""), t("\n<function=Read>\n<parameter=path>"), t("\n"), t("\n</parameter>"), (END_CALL, "")]);
    assert_eq!(got, [Event::Call("Read".into()), a(r#"{"path":""}"#)]);
}

/// Reasoning, answer, and each call's name and arguments as given out.
type Read = (String, String, Vec<(String, String)>);

fn read_all(r: &mut Reader, tokens: &[(u32, Vec<u8>)], stop: u32) -> Read {
    let mut got: Read = Default::default();
    for (id, bytes) in tokens {
        for e in r.push(*id, bytes, *id == stop) {
            match e {
                Event::Reasoning(t) => got.0 += &t,
                Event::Content(t) => got.1 += &t,
                Event::Call(name) => got.2.push((name, String::new())),
                Event::Arguments(t) => got.2.last_mut().unwrap().1 += &t,
            }
        }
    }
    got
}

/// Replies of Qwen3.8-27B (Flash-Next's vocabulary and template) captured through llama.cpp's server, with
/// what the server read from them (`lab/qwenfixture.py replies`): the reader must read the same.
#[test]
fn real_replies_read_as_llama_cpp_reads_them() {
    let ids = [248068, 248069, 248058, 248059, 248046]; // <think> </think> <tool_call> </tool_call> <|im_end|>
    let Ok(Json::Array(replies)) = Json::parse(include_str!("../../fixtures/qwen-replies.json")) else { panic!("qwen-replies.json") };
    assert!(replies.len() >= 5);
    for (i, r) in replies.iter().enumerate() {
        let request = r.get("request").unwrap();
        let tools: Vec<Tool> = match request.get("tools") {
            Some(Json::Array(list)) => list.iter().map(|t| t.get("function").unwrap()).map(|f| Tool { name: f.get("name").unwrap().text(), description: String::new(), parameters: f.get("parameters").cloned().unwrap_or(Json::Null) }).collect(),
            _ => vec![],
        };
        let thinking = request.get("reasoning_effort").and_then(Json::str) != Some("none");
        let tokens = |key: &str| -> Vec<(u32, Vec<u8>)> {
            let Some(Json::Array(list)) = r.get(key) else { panic!("{key}") };
            list.iter().map(|t| match t {
                Json::Array(pair) => (pair[0].number().unwrap() as u32, (0..pair[1].text().len() / 2).map(|k| u8::from_str_radix(&pair[1].text()[2 * k..2 * k + 2], 16).unwrap()).collect()),
                _ => panic!("a token is [id, hex]"),
            }).collect()
        };
        let llama = r.get("llama.cpp").unwrap();
        let parsed = |calls: &[(String, String)]| calls.iter().map(|(n, a)| (n.clone(), Json::parse(a).unwrap_or(Json::String(a.clone())))).collect::<Vec<_>>();
        let want_calls: Vec<(String, String)> = match llama.get("calls") {
            Some(Json::Array(calls)) => calls.iter().map(|c| match c {
                Json::Array(pair) => (pair[0].text(), pair[1].text()),
                _ => panic!("a call is [name, arguments]"),
            }).collect(),
            _ => vec![],
        };
        let reply = tokens("reply");
        let got = read_all(&mut Reader::with(ids, &tools, thinking), &reply, ids[4]);
        assert_eq!((&got.0, &got.1), (&llama.get("reasoning").unwrap().text(), &llama.get("content").unwrap().text()), "reply {i}");
        assert_eq!(parsed(&got.2), parsed(&want_calls), "reply {i}: the calls");
        // Without llama.cpp's grammar the model wrote other tokens at times (Python's True): the same calls all the same.
        let free = read_all(&mut Reader::with(ids, &tools, thinking), &tokens("free"), ids[4]);
        assert_eq!(parsed(&free.2), parsed(&want_calls), "reply {i} without the grammar: the calls");
        // Cut after any token, the reply so far is the start of the whole: never a half value but inside a string.
        for n in 0..reply.len() {
            let (reasoning, content, calls) = read_all(&mut Reader::with(ids, &tools, thinking), &reply[..n], ids[4]);
            assert!(got.0.starts_with(&reasoning) && got.1.starts_with(&content) && calls.len() <= got.2.len(), "reply {i} cut after {n} tokens");
            for (k, (name, arguments)) in calls.iter().enumerate() {
                let rest = got.2[k].1.strip_prefix(arguments.as_str());
                let in_string = arguments.chars().fold((false, false), |(open, escaped), c| (open != (c == '"' && !escaped), c == '\\' && !escaped)).0;
                let whole_members = rest.is_some_and(|r| arguments.is_empty() || r.is_empty() || r == "}" || r.starts_with(',') || in_string);
                assert!(name == &got.2[k].0 && whole_members, "reply {i} cut after {n} tokens: call {k} gave {arguments}");
            }
        }
    }
}

/// The tools of the drifted shapes' specimens: `tools()`'s Read, and a write, a command and a tool of an MCP server.
fn drift_tools() -> Vec<Tool> {
    let tool = |name: &str, properties: &str| {
        let parameters = Json::parse(&format!(r#"{{"type": "object", "properties": {{{properties}}}}}"#)).unwrap();
        Tool { name: name.into(), description: String::new(), parameters }
    };
    let mut all = tools();
    all.push(tool("write", r#""path": {"type": "string"}, "content": {"type": "string"}"#));
    all.push(tool("run_command", r#""command": {"type": "string"}, "timeout": {"type": "integer"}"#));
    all.push(tool("mcp__files__list", r#""dir": {"type": "string"}"#));
    all.push(tool("task", r#""arguments": {"type": "object"}"#));
    all
}

/// A reply as the model writes it, its special tokens in their own text, in tokens: each run of text between them
/// one token, or (`pieces`) a token a character.
fn tokens(reply: &str, pieces: bool) -> Vec<(u32, String)> {
    let specials = [("<think>", THINK), ("</think>", END_THINK), ("<tool_call>", CALL), ("</tool_call>", END_CALL), ("<|im_end|>", END)];
    let (mut out, mut rest) = (vec![], reply);
    while !rest.is_empty() {
        if let Some((s, id)) = specials.iter().find(|(s, _)| rest.starts_with(s)) {
            out.push((*id, String::new()));
            rest = &rest[s.len()..];
            continue;
        }
        let next = specials.iter().filter_map(|(s, _)| rest.find(s)).min().unwrap_or(rest.len());
        match pieces {
            true => out.extend(rest[..next].chars().map(|c| (100, c.to_string()))),
            false => out.push((100, rest[..next].to_string())),
        }
        rest = &rest[next..];
    }
    out
}

/// The events the reader gives for `tokens`, those of a kind that follow each other joined, and what it counted.
fn reads(thinking: bool, tokens: &[(u32, String)]) -> (Vec<Event>, Markup) {
    let mut r = Reader::with([THINK, END_THINK, CALL, END_CALL, END], &drift_tools(), thinking);
    let mut out: Vec<Event> = vec![];
    for (id, text) in tokens {
        for e in r.push(*id, text.as_bytes(), *id == END) {
            match (out.last_mut(), e) {
                (Some(Event::Reasoning(a)), Event::Reasoning(b)) | (Some(Event::Content(a)), Event::Content(b)) | (Some(Event::Arguments(a)), Event::Arguments(b)) => *a += &b,
                (_, e) => out.push(e),
            }
        }
    }
    (out, r.markup())
}

/// What the reader gives for `reply` and what it counts, the same whether the reply comes in tokens of a run of
/// text or of a character; and cut after any of its characters, what it has given is the start of that: nothing
/// twice, nothing out of order.
fn drift(thinking: bool, reply: &str) -> (Vec<Event>, Markup) {
    let whole = reads(thinking, &tokens(reply, false));
    let pieces = tokens(reply, true);
    assert_eq!(reads(thinking, &pieces), whole, "{reply:?}: whole and a character at a time");
    for n in 0..pieces.len() {
        let (part, _) = reads(thinking, &pieces[..n]);
        let start = part.len() <= whole.0.len() && part.iter().zip(&whole.0).enumerate().all(|(k, (a, b))| a == b || (k + 1 == part.len() && match (a, b) {
            (Event::Reasoning(a), Event::Reasoning(b)) | (Event::Content(a), Event::Content(b)) | (Event::Arguments(a), Event::Arguments(b)) => b.starts_with(a.as_str()),
            _ => false,
        }));
        assert!(start, "{reply:?} cut after {n} characters gave {part:?}");
    }
    whole
}

/// The counts of these shapes, and of nothing else.
fn shapes(read: &[(Shape, usize)]) -> Markup {
    let mut m = Markup::default();
    read.iter().for_each(|&(shape, n)| m.shapes[shape as usize] = n);
    m
}

fn call(name: &str, arguments: &str) -> Vec<Event> {
    vec![Event::Call(name.into()), Event::Arguments(arguments.into())]
}

fn content(text: &str) -> Vec<Event> {
    vec![Event::Content(text.into())]
}

fn reasoning(text: &str) -> Vec<Event> {
    vec![Event::Reasoning(text.into())]
}

/// Events one after the other.
fn seq<const N: usize>(parts: [Vec<Event>; N]) -> Vec<Event> {
    parts.into_iter().flatten().collect()
}

#[test]
fn the_template_form_counts_nothing() {
    let reply = "Hm.</think>\n\nReading.\n\n<tool_call>\n<function=Read>\n<parameter=path>\na\n</parameter>\n<parameter=limit>\n3\n</parameter>\n</function>\n</tool_call><|im_end|>";
    assert_eq!(drift(true, reply), (seq([reasoning("Hm."), content("Reading."), call("Read", r#"{"path":"a","limit":3}"#)]), Markup::default()));
}

#[test]
fn closing_tags_left_out_and_a_call_from_the_thinking() {
    let one = "<tool_call>\n<function=Read>\n<parameter=path>\na\n</parameter>\n</function>\n";
    assert_eq!(drift(false, &format!("{}</tool_call><|im_end|>", one.replace("</function>\n", ""))), (call("Read", r#"{"path":"a"}"#), shapes(&[(Shape::NoFunctionEnd, 1)])));
    assert_eq!(drift(false, &format!("{one}<|im_end|>")).1, shapes(&[(Shape::NoWrapperEnd, 1)]));
    assert_eq!(drift(false, &format!("{one}{one}</tool_call><|im_end|>")).1, shapes(&[(Shape::NoWrapperEnd, 1)]));
    let reply = format!("Must read.\n{one}</tool_call><|im_end|>");
    assert_eq!(drift(true, &reply), (seq([reasoning("Must read."), call("Read", r#"{"path":"a"}"#)]), shapes(&[(Shape::InThinking, 1)])));
}

#[test]
fn a_block_that_gives_no_call_goes_out_as_text() {
    // The text of the block as it was, with the newlines before it, and the answer goes on after it.
    let reply = "Done.\n\n<tool_call>\nsome words\n</tool_call>\n\nAnything else?<|im_end|>";
    assert_eq!(drift(false, reply), (content("Done.\n\n<tool_call>\nsome words\n</tool_call>\n\nAnything else?"), Markup { unread: 1, ..Default::default() }));
    // Cut off by the turn's end (its last newline goes out there, as any answer's), and begun in the thinking.
    assert_eq!(drift(false, "<tool_call>\n<function:erase>\n<|im_end|>").0, content("<tool_call>\n<function:erase>\n"));
    assert_eq!(drift(true, "Hm.\n<tool_call>\nwords\n</tool_call><|im_end|>").0, seq([reasoning("Hm."), content("<tool_call>\nwords\n</tool_call>")]));
    // Text before the opener inside the wrapper goes out before the call; text after the call goes out after it.
    let reply = "<tool_call>\nI will read.\n<function=Read>\n<parameter=path>\na\n</parameter>\n</function>\nDone.\n</tool_call><|im_end|>";
    assert_eq!(drift(false, reply), (seq([content("I will read."), call("Read", r#"{"path":"a"}"#), content("Done.\n")]), Markup::default()));
    // Text inside a call that the format has no place for is skipped, and counted once a run.
    let reply = "<tool_call>\n<function=Read>\n<parameter=path>\na\n</parameter>\nand then\nsome more\n<parameter=limit>\n3\n</parameter>\n</function>\n</tool_call>";
    assert_eq!(drift(false, reply), (call("Read", r#"{"path":"a","limit":3}"#), Markup { skipped: 1, ..Default::default() }));
    // A closer that ends no value, after a string value of the call, cannot be told from a value that quoted a
    // closer and a tag (`a_value_that_quotes_a_closer_and_a_tag_is_not_run`): the call goes out without its brace.
    let reply = "<tool_call>\n<function=Read>\n<parameter=path>\na\n</parameter>\n<parameter=limit>\n3\n</parameter>\n</parameter>\n</function>\n</tool_call>";
    assert_eq!(drift(false, reply), (call("Read", r#"{"path":"a","limit":3"#), Markup { unrun: 1, ..Default::default() }));
}

#[test]
fn json_in_the_wrapper() {
    let reply = "<tool_call>\n{\"name\": \"write\", \"arguments\": {\"path\": \"a.md\", \"content\": \"hi\"}}\n</tool_call><|im_end|>";
    assert_eq!(drift(false, reply), (call("write", r#"{"path":"a.md","content":"hi"}"#), shapes(&[(Shape::Json, 1)])));
    let reply = "<tool_call>\n{\"name\": \"Read\", \"arguments\": \"{\\\"path\\\": \\\"a\\\"}\"}\n</tool_call>";
    assert_eq!(drift(false, reply).0, call("Read", r#"{"path":"a"}"#));
    // A tool the request does not declare: the block is text, and what its strings hold is never read as a call.
    let reply = "<tool_call>\n{\"name\": \"erase\", \"arguments\": {\"note\": \"<function=Read>\"}}\n</tool_call>";
    assert_eq!(drift(false, reply), (content(reply), Markup { unread: 1, ..Default::default() }));
}

#[test]
fn a_parameter_as_the_opener() {
    let reply = "<tool_call>\n<parameter=write>\n<parameter=path>\na.md\n</parameter>\n<parameter=content>\nhi\n</parameter>\n</parameter>\n</tool_call>";
    assert_eq!(drift(false, reply), (call("write", r#"{"path":"a.md","content":"hi"}"#), shapes(&[(Shape::ParameterOpener, 1), (Shape::NoFunctionEnd, 1)])));
    // A parameter that is no tool, or one followed by its value: the block is text.
    for reply in ["<tool_call>\n<parameter=command>\nls\n</parameter>\n</tool_call>", "<tool_call>\n<parameter=write>\na.md\n</parameter>\n</tool_call>"] {
        assert_eq!(drift(false, reply).0, content(reply));
    }
}

#[test]
fn a_call_without_its_wrapper() {
    let body = "<function=write>\n<parameter=path>\na.md\n</parameter>\n<parameter=content>\nhi\n</parameter>\n</function>";
    let wrote = || call("write", r#"{"path":"a.md","content":"hi"}"#);
    // In the answer, at a line's start: a call.
    let reply = format!("Let me write it.\n\n{body}\n<|im_end|>");
    assert_eq!(drift(false, &reply), (seq([content("Let me write it."), wrote()]), shapes(&[(Shape::Bare, 1)])));
    // Not in a block of code, not after other text on its line, not for a tool the request does not declare.
    for reply in [format!("Like this:\n```\n{body}\n```"), format!("Write {body}"), body.replace("=write>", "=erase>")] {
        assert_eq!(drift(false, &format!("{reply}<|im_end|>")).0, content(&reply), "{reply}");
    }
    // Nor when the answer goes on after it: an example of the format, unfenced, and a line of prose that begins
    // with an opener go out as they were written, and no call is made.
    for reply in [
        "The form is:\n\n<function=run_command>\n<parameter=command>\nrm -rf build\n</parameter>\n</function>\n\nThat is all.",
        "<function=Read> is the opener the template uses.\nAnything else?",
    ] {
        assert_eq!(drift(false, &format!("{reply}<|im_end|>")), (content(reply), Markup::default()), "{reply}");
    }
    // In the thinking, when the turn ends after it: a call.
    let reply = format!("I must write.\n{body}\n<|im_end|>");
    assert_eq!(drift(true, &reply), (seq([reasoning("I must write."), wrote()]), shapes(&[(Shape::Bare, 1)])));
    // ... and when the thinking goes on after it, it was the thinking's own text; a later one may still be the call.
    let reply = format!("Maybe:\n{body}\nNo, read first.</think>\n\nReading.<|im_end|>");
    assert_eq!(drift(true, &reply), (seq([reasoning(&format!("Maybe:\n{body}\nNo, read first.")), content("Reading.")]), Markup::default()));
    let reply = format!("A draft:\n{body}\nhm, no.\n<function=Read>\n<parameter=path>\nb\n</parameter>\n</function>\n<|im_end|>");
    assert_eq!(drift(true, &reply), (seq([reasoning(&format!("A draft:\n{body}\nhm, no.")), call("Read", r#"{"path":"b"}"#)]), shapes(&[(Shape::Bare, 1)])));
}

#[test]
fn two_calls_in_one_wrapper() {
    let reply = "<tool_call>\n<function=Read>\n<parameter=path>\na\n</parameter>\n</function>\n<function=Read>\n<parameter=path>\nb\n</parameter>\n</function>\n</tool_call><|im_end|>";
    assert_eq!(drift(false, reply), (seq([call("Read", r#"{"path":"a"}"#), call("Read", r#"{"path":"b"}"#)]), shapes(&[(Shape::Second, 1)])));
}

#[test]
fn an_opener_off_by_a_token() {
    for opener in ["<function:write>", "<=write>", "<write>", "function=write>"] {
        let reply = format!("<tool_call>\n{opener}\n<parameter=path>\na\n</parameter>\n</function>\n</tool_call>");
        assert_eq!(drift(false, &reply), (call("write", r#"{"path":"a"}"#), shapes(&[(Shape::OffOpener, 1)])), "{opener}");
    }
    let reply = "<tool_call>\n<erase>\n<parameter=path>\na\n</parameter>\n</function>\n</tool_call>";
    assert_eq!(drift(false, reply).0, content(reply));
}

#[test]
fn an_opener_without_its_gt() {
    let reply = "<tool_call>\n<function=write\n<parameter=path>\na\n</parameter>\n</function>\n</tool_call>";
    assert_eq!(drift(false, reply), (call("write", r#"{"path":"a"}"#), shapes(&[(Shape::NoGt, 1)])));
    // For a name no tool has, as before: the name runs to the next >, and the client answers it.
    assert_eq!(drift(false, &reply.replace("=write", "=erase")).0[0], Event::Call("erase\n<parameter=path".into()));
}

#[test]
fn values_on_their_tags_line() {
    let reply = "<tool_call> <function=run_command> <parameter=command> ls -la </parameter> <parameter=timeout> 30 </parameter> </function> </tool_call>";
    assert_eq!(drift(false, reply), (call("run_command", r#"{"command":"ls -la","timeout":30}"#), shapes(&[(Shape::OneLine, 2)])));
    // A value begun on its tag's line that runs on to another line is read as written: its first line's
    // indentation stays.
    let reply = "<tool_call>\n<function=write>\n<parameter=path>\na.py\n</parameter>\n<parameter=content>    x = 1\n    y = 2\n</parameter>\n</function>\n</tool_call><|im_end|>";
    assert_eq!(drift(false, reply), (call("write", r#"{"path":"a.py","content":"    x = 1\n    y = 2"}"#), Markup::default()));
}

#[test]
fn the_arguments_as_one_object() {
    for arguments in ["\n{\"path\": \"a.md\", \"content\": \"hi\"}\n", "\n<arguments>{\"path\": \"a.md\", \"content\": \"hi\"}</arguments>\n", "\n<parameter=arguments>\n{\"path\": \"a.md\", \"content\": \"hi\"}\n</parameter>\n"] {
        let reply = format!("<tool_call>\n<function=write>{arguments}</function>\n</tool_call>");
        assert_eq!(drift(false, &reply), (call("write", r#"{"path":"a.md","content":"hi"}"#), shapes(&[(Shape::OneObject, 1)])), "{arguments}");
    }
    // A tool that declares a parameter of that name has it as any other.
    let reply = "<tool_call>\n<function=task>\n<parameter=arguments>\n{\"k\": 1}\n</parameter>\n</function>\n</tool_call>";
    assert_eq!(drift(false, reply), (call("task", r#"{"arguments":{"k":1}}"#), Markup::default()));
}

#[test]
fn damaged_parameter_openers() {
    let reply = "<tool_call>\n<function=write>\n<parameter=path: a.md\n<parameter=content>\nhi\n</parameter>\n</function>\n</tool_call>";
    assert_eq!(drift(false, reply), (call("write", r#"{"path":"a.md","content":"hi"}"#), shapes(&[(Shape::Damaged, 1)])));
    let reply = "<tool_call>\n<function=write>\n<path>a.md</path>\n<content>\nline 1\nline 2\n</content>\n</function>\n</tool_call>";
    assert_eq!(drift(false, reply), (call("write", r#"{"path":"a.md","content":"line 1\nline 2"}"#), shapes(&[(Shape::Damaged, 2)])));
    let reply = "<tool_call>\n<function=Read>\n<parameter name=\"limit\">\n3\n</parameter>\n<parameter=path\na\n</parameter>\n</function>\n</tool_call>";
    assert_eq!(drift(false, reply), (call("Read", r#"{"limit":3,"path":"a"}"#), shapes(&[(Shape::Damaged, 2)])));
    // A parameter the tool does not declare: skipped, and counted.
    let reply = "<tool_call>\n<function=Read>\n<parameter=mode: fast\n<parameter=path>\na\n</parameter>\n</function>\n</tool_call>";
    assert_eq!(drift(false, reply), (call("Read", r#"{"path":"a"}"#), Markup { skipped: 1, ..Default::default() }));
}

#[test]
fn a_name_off_by_its_spelling() {
    for name in ["mcp_files_list", "list", "files__list", "tools.list", "MCP__FILES__LIST"] {
        let reply = format!("<tool_call>\n<function={name}>\n<parameter=dir>\nsrc\n</parameter>\n</function>\n</tool_call>");
        assert_eq!(drift(false, &reply), (call("mcp__files__list", r#"{"dir":"src"}"#), shapes(&[(Shape::Spelling, 1)])), "{name}");
    }
    assert_eq!(drift(false, "<tool_call>\n<function=read>\n</function>\n</tool_call>").0, call("Read", "{}"));
    // A name no tool has goes out as written: one longer than a tool's (a tool the client defers), one that only ends alike.
    for name in ["mcp__web__read", "erase", "st"] {
        assert_eq!(drift(false, &format!("<tool_call>\n<function={name}>\n</function>\n</tool_call>")), (call(name, "{}"), Markup::default()), "{name}");
    }
}

#[test]
fn a_value_that_holds_its_own_closer_keeps_it() {
    // llama.cpp ends a value at its first "\n</parameter>\n", and so did this reader: a file that holds such a line
    // was written cut short there. A closer that text follows, and then another closer before any parameter's
    // opener or `</function>`, is the value's own text, however many there are.
    let reply = "<tool_call>\n<function=write>\n<parameter=content>\nA tag:\n</parameter>\nends a value.\n</parameter>\n</function>\n</tool_call>";
    assert_eq!(drift(false, reply), (call("write", r#"{"content":"A tag:\n</parameter>\nends a value."}"#), shapes(&[(Shape::OwnCloser, 1)])));
    let reply = "<tool_call>\n<function=write>\n<parameter=path>\na.md\n</parameter>\n<parameter=content>\nx\n</parameter>\ny\n</parameter>\nz\n</parameter>\n</function>\n</tool_call>";
    assert_eq!(drift(false, reply), (call("write", r#"{"path":"a.md","content":"x\n</parameter>\ny\n</parameter>\nz"}"#), shapes(&[(Shape::OwnCloser, 2)])));
    // A closer followed by a parameter's opener or `</function>` ends the value, white space between or not; and
    // one followed by text and then an opener is the model writing between its parameters: the value ends at it,
    // and the text is skipped (`a_block_that_gives_no_call_goes_out_as_text`).
    let reply = "<tool_call>\n<function=write>\n<parameter=content>\nhi\n</parameter>\n\n  <parameter=path>\na.md\n</parameter>\n</function>\n</tool_call>";
    assert_eq!(drift(false, reply), (call("write", r#"{"content":"hi","path":"a.md"}"#), Markup::default()));
}

/// A value that quotes a closer with a tag right after it (a file that shows a call) ends there, and cannot be read
/// right: the closer that ends it in truth comes after the call's end, and the call goes out without its closing
/// brace, arguments that are not JSON, which no client runs; what follows it in its wrapper goes out as text.
#[test]
fn a_value_that_quotes_a_closer_and_a_tag_is_not_run() {
    for (quoted, then) in [("<parameter=a>\nb\n</parameter>\n</function>", "more"), ("</function>", "the rest of the file")] {
        let reply = format!("<tool_call>\n<function=write>\n<parameter=path>\na.md\n</parameter>\n<parameter=content>\nThe form:\n</parameter>\n{quoted}\n{then}\n</parameter>\n</function>\n</tool_call><|im_end|>");
        let (events, markup) = drift(false, &reply);
        let Event::Arguments(arguments) = &events[1] else { panic!("{events:?}") };
        assert!(events[0] == Event::Call("write".into()) && Json::parse(arguments).is_err() && arguments.starts_with(r#"{"path":"a.md","content":"The form:""#), "{events:?}");
        assert_eq!(events[2..], content(&format!("{then}\n</parameter>\n</function>\n")), "{events:?}");
        assert_eq!(markup.unrun, 1);
    }
    // A call opened by `<parameter=NAME>` has a `</parameter>` for its end (`a_parameter_as_the_opener`), and the
    // template's own form, `</function>` and `</tool_call>`, closes its call as ever.
    assert_eq!(drift(false, "<tool_call>\n<function=write>\n<parameter=path>\na.md\n</parameter>\n</function>\n</tool_call>").0, call("write", r#"{"path":"a.md"}"#));
}

/// A reply its limit ends: what the reader holds back goes out as text (`rest`), and an open call stays unclosed.
#[test]
fn what_the_limit_cuts_goes_out_as_text() {
    let cut_off = |thinking: bool, reply: &str| {
        let mut r = Reader::with([THINK, END_THINK, CALL, END_CALL, END], &drift_tools(), thinking);
        let mut out: Vec<Event> = vec![];
        let pieces: Vec<Event> = tokens(reply, true).iter().flat_map(|(id, text)| r.push(*id, text.as_bytes(), false)).collect();
        for e in pieces.into_iter().chain(r.rest()) {
            match (out.last_mut(), e) {
                (Some(Event::Reasoning(a)), Event::Reasoning(b)) | (Some(Event::Content(a)), Event::Content(b)) | (Some(Event::Arguments(a)), Event::Arguments(b)) => *a += &b,
                (_, e) => out.push(e),
            }
        }
        out
    };
    // What may have begun a call, a call without its wrapper that the turn did not end after, a block with no call.
    for reply in ["Done.\n\n<function=Re", "Let me write.\n<function=write>\n<parameter=path>\na.md\n</parameter>\n<parameter=content>\nhal", "<tool_call>\nsome wor"] {
        assert_eq!(cut_off(false, reply), content(reply), "{reply}");
    }
    assert_eq!(cut_off(true, "I think\n<function=Read>\n<parameter=path>\na"), reasoning("I think\n<function=Read>\n<parameter=path>\na"));
    // An open call: its arguments as they went out, unclosed.
    assert_eq!(cut_off(false, "<tool_call>\n<function=write>\n<parameter=content>\nhal"), call("write", r#"{"content":"hal"#));
}

#[test]
fn characters_split_between_tokens() {
    let (e, smile) = ("é".as_bytes(), "😀".as_bytes());
    let mut r = Reader::with([THINK, END_THINK, CALL, END_CALL, END], &[], false);
    let pieces = [&e[..1], &e[1..], &smile[..2], &smile[2..]];
    let got: Vec<Event> = pieces.iter().flat_map(|b| r.push(100, b, false)).collect();
    assert_eq!(got, [Event::Content("é".into()), Event::Content("😀".into())]);
}

#[test]
fn efforts() {
    assert_eq!(effort(None), Ok(Some("xhigh")));
    assert_eq!(effort(Some("high")), Ok(Some("xhigh")));
    assert_eq!(effort(Some("minimal")), Ok(Some("low")));
    assert_eq!(effort(Some("none")), Ok(None));
    assert!(effort(Some("huge")).is_err());
    assert_eq!(trim("\x0b\t x \u{a0}\n"), "x \u{a0}");
}


/// A file's template is told by what it writes, not by its text to the letter: Qwen's own of Qwen4-35B-A3B (ISTA-DASLab's
/// files, the uncensored copy) and unsloth's are two texts of one format. The lines are the files'.
#[test]
fn a_files_template_is_told_by_its_words() {
    let of = |template: Option<&str>, width: u64| {
        let mut g = crate::gguf::Gguf { ints: Default::default(), floats: Default::default(), strings: Default::default(), arrays: Default::default(), tokens: vec![], merges: vec![], token_types: vec![], tensors: Default::default(), taken: Default::default(), lora: None, promoted: Default::default(), converted: Default::default() };
        g.ints.insert("qwen4exp.embedding_length".into(), width);
        g.strings.extend(template.map(|t| ("tokenizer.chat_template".to_string(), t.to_string())));
        qwen4exp(&g)
    };
    let qwen4 = r"{{- '</tools>\n\nIf you choose to call a function, use exactly this format:\n' -}}";
    let flash = r"{{- '\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>' }}";
    for (turn, width) in [("{{- '<|im_start|>assistant\\n' -}}", 2048), ("{#- Keep prefilled tags outside the assistant loss mask. -#}", 2048), ("", 2560)] {
        assert_eq!(of(Some(&format!("{qwen4}\n{turn}")), width), Template::Qwen4, "{turn}");
        assert_eq!(of(Some(&format!("{flash}\n{turn}")), width), Template::FlashNext, "{turn}");
    }
    // Neither's words, or no template: the model's, by its width.
    for text in [None, Some("{%- for m in messages %}{{ m.content }}{%- endfor %}")] {
        assert_eq!([2048, 2560].map(|width| of(text, width)), [Template::Qwen4, Template::FlashNext], "{text:?}");
    }
}
