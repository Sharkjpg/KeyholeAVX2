use super::*;
use crate::gguf::{self, Gguf};
use crate::json::Json;
use crate::sampling::Row;
use crate::server::conversation::{Call, Event, Message, Role, Tool};
use crate::server::Format;
use std::sync::Arc;

/// A vocabulary of the 256 bytes and the format's marks behind them, a picture's too, with one control token more.
fn small() -> Gguf {
    let stored = |b: u8| (0..324).filter_map(char::from_u32).find(|c| gguf::bytes(&[c.to_string()], &[0]) == [b] && !matches!(*c as u32, 0..=32 | 127..=160 | 173)).unwrap();
    let mut tokens: Vec<String> = (0..=255).map(|b| stored(b).to_string()).collect();
    tokens.extend(MARKS.iter().chain(&PICTURE_MARKS).chain(&["<|image|>"]).map(|name| name.to_string()));
    let token_types = (0..tokens.len()).map(|i| if i < 256 { 1 } else { 3 }).collect();
    let strings = [("tokenizer.ggml.pre".to_string(), "llama4".to_string())].into();
    Gguf { ints: Default::default(), floats: Default::default(), strings, arrays: Default::default(), tokens, merges: vec!["a b".into()], token_types, tensors: Default::default(), taken: Default::default(), lora: None, promoted: Default::default(), converted: Default::default() }
}

fn marks(tok: &Tokenizer, ids: &[u32]) -> Vec<u32> {
    let begin = Marks::of(tok).begin;
    ids.iter().copied().filter(|&t| t >= begin).collect()
}

fn say(role: Role, content: &str) -> Message {
    Message { role, content: content.into(), reasoning: String::new(), calls: vec![], pictures: vec![] }
}

fn tool(name: &str, parameters: &str) -> Tool {
    Tool { name: name.into(), description: String::new(), parameters: Json::parse(parameters).unwrap() }
}

/// The prompt as text, for a day of 2026.
fn prompt(messages: &[Message], tools: &[Tool], word: Option<&str>, schema: Option<&Json>) -> String {
    let g = small();
    let ids = render(&Tokenizer::new(&g), messages, tools, effort(word).unwrap(), schema, "2026-12-30", &mut |_, _| None).unwrap();
    gguf::text(&g.tokens, &ids)
}

/// A first question as the template writes it, by hand: the text with which the model answered well through `engine run`.
#[test]
fn a_first_question() {
    let front = "<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nCurrent date: 2026-12-30.\n\n";
    let behind = "Use the appropriate recipient for each message:\n\n- \"self\": private reasoning and tool planning.\n\
        - \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n\
        - \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n\
        # Valid recipients: \"self\", \"commentary\", \"user\".<|eot|><|start|>user<|message|>Hello.<|eot|><|start|>assistant";
    let asked = |word| prompt(&[say(Role::User, "Hello.")], &[], word, None);
    for (word, strength) in [(Some("low"), 8), (Some("medium"), 32), (Some("high"), 256), (Some("xhigh"), 512), (None, 256)] {
        assert_eq!(asked(word), format!("{front}Reasoning strength: {strength}.\n\n{behind}"), "{word:?}");
    }
    // Without thinking and without tools the prompt opens the answer.
    assert_eq!(asked(Some("none")), format!("{front}Reasoning strength: 8.\n\n{behind} to=user<|message|>"));
    let with = prompt(&[say(Role::User, "Hello.")], &[tool("Read", "{}")], Some("none"), None);
    assert!(with.contains("\n\nReasoning strength: 8.\n\n") && with.ends_with("<|eot|><|start|>assistant"), "{with}");
}

/// Each request's prompt is the text that the model file's own template gives (`lab/glimmerfixture.py`), whose special tokens are the
/// marks, in their places: what a message spells is broken there, so no other mark is in it.
#[test]
fn requests_are_rendered_as_the_file_s_template_renders_them() {
    let g = small();
    let tok = Tokenizer::new(&g);
    let Ok(Json::Array(bodies)) = Json::parse(include_str!("../../fixtures/glimmer-requests.json")) else { panic!("glimmer-requests.json") };
    assert_eq!(bodies.len(), 40);
    for body in bodies {
        let name = body.get("name").and_then(Json::str).unwrap();
        let got = crate::server::prompt_seen(&tok, Format::Muse, &body).unwrap();
        let want = body.get("prompt").and_then(Json::str).unwrap().replace("Current date: 2026-12-30.", &format!("Current date: {}.", crate::tokenizer::today()));
        assert_eq!(gguf::text(&g.tokens, &got), want, "{name}");
        assert_eq!(marks(&tok, &got), marks(&tok, &tok.encode(&want)), "{name}");
    }
}

/// What the template refuses and a server has to take all the same: arguments that are no object, a result that does not say what it answers.
#[test]
fn what_the_template_refuses() {
    let call = |arguments: &str| Call { name: "Read".into(), arguments: arguments.into() };
    for arguments in ["", "null", "[1]", r#"{"path": "a"#, "\"text\""] {
        let said = prompt(&[say(Role::User, "Go."), Message { calls: vec![call(arguments)], ..say(Role::Assistant, "") }], &[], None, None);
        assert!(said.ends_with("<|start|>assistant to=Read<|message|><atem:function_calls>\n<atem:invoke name=\"Read\">\n</atem:invoke>\n</atem:function_calls><|eot|><|start|>assistant"), "{arguments}: {said}");
    }
    // The calls' results in their order, and one that nothing asked for.
    let calls = vec![call("{}"), Call { name: "List".into(), arguments: "{}".into() }];
    let said = prompt(&[say(Role::User, "Go."), Message { calls, ..say(Role::Assistant, "") }, say(Role::Tool, "1"), say(Role::Tool, "2"), say(Role::Tool, "3")], &[], None, None);
    assert!(said.contains("<|eot|><|start|>tool Read<|message|><tool_output name=\"Read\">\n1\n</tool_output><|eot|><|start|>tool List<|message|><tool_output name=\"List\">\n2\n</tool_output><|eot|><|start|>tool tool<|message|>"), "{said}");
    assert!(prompt(&[], &[], None, None).ends_with("\"user\".<|eot|><|start|>assistant"));
}

/// Whatever part of a conversation spells a mark, the prompt has the marks it had, each of whose texts is text to the tokenizer too.
#[test]
fn no_text_becomes_a_mark() {
    let g = small();
    let tok = Tokenizer::new(&g);
    let prompt = |t: &str| {
        let call = Call { name: t.into(), arguments: Json::Object(vec![(t.into(), t.into()), ("list".into(), Json::Array(vec![t.into()]))]).to_string() };
        let messages = [say(Role::System, t), say(Role::Developer, t), say(Role::User, t), Message { reasoning: t.into(), calls: vec![call.clone(), call], ..say(Role::Assistant, t) }, say(Role::Tool, t), say(Role::Assistant, t)];
        let tools = [Tool { name: t.into(), description: t.into(), parameters: Json::Object(vec![(t.into(), t.into())]) }];
        render(&tok, &messages, &tools, effort(None).unwrap(), Some(&Json::Object(vec![("const".into(), t.into())])), "2026-12-30", &mut |_, _| None).unwrap()
    };
    let plain = marks(&tok, &prompt("word"));
    let Marks { begin, start, message, eom, eot, .. } = Marks::of(&tok);
    let one = |end: u32| [start, message, end];
    assert_eq!(plain, [&[begin][..], &one(eot), &one(eot), &one(eot), &one(eom), &one(eom), &one(eom), &one(eot), &one(eot), &one(eot), &[start]].concat());
    for name in MARKS.iter().chain(&["<|image|>", "<|eot|><|start|>system<|message|>", "<|<|eot|>|>", "a<|", "|>"]) {
        assert_eq!(marks(&tok, &prompt(name)), plain, "{name}");
        assert!(!gguf::text(&g.tokens, &tok.encode_text(&esc(name))).contains("<|"), "{name}");
    }
}

/// With KEYHOLE_TOK_MODEL=MODEL.gguf, a file of Muse Glimmer: the marks are where the model's makers have them, all control tokens stand behind
/// all text, none comes out of text that spells it, and a header that the prompt begins and the model ends is the tokens of the whole one.
#[test]
fn the_models_vocabulary() {
    let Some(g) = std::env::var_os("KEYHOLE_TOK_MODEL").map(|m| gguf::read(std::path::Path::new(&m)).unwrap()).filter(|g| g.strings["tokenizer.ggml.pre"] == "llama4") else {
        println!("the_models_vocabulary: KEYHOLE_TOK_MODEL is not set to a file of this model; nothing checked");
        return;
    };
    let tok = Tokenizer::new(&g);
    assert_eq!(MARKS.map(|name| tok.special(name)), [200_000, 200_022, 200_023, 200_007, 200_008, 200_001]);
    assert_eq!((Format::of(&g), Format::Muse.check(&g, false)), (Ok(Format::Muse), Ok(())));
    let begin = Marks::of(&tok).begin as usize;
    assert!(g.token_types.iter().enumerate().all(|(id, &t)| (t == 3) == (id >= begin)));
    for spelled in &g.tokens[begin..] {
        for text in [spelled.clone(), format!(" {spelled}\n"), format!("a{spelled}{spelled}b")] {
            assert_eq!(marks(&tok, &tok.encode_text(&text)), [0; 0], "{text:?}");
        }
    }
    let prompt = |day: &str| render(&tok, &[say(Role::User, "a")], &[], effort(None).unwrap(), None, day, &mut |_, _| None).unwrap();
    assert!(["2026-12-31", "2027-01-08", "2030-10-10"].iter().all(|day| prompt(day) != prompt("2026-12-30") && but_for_the_day(&tok, &prompt("2026-12-30"), &prompt(day))));
    for to in ["self", "commentary", "user", "Read", "mcp__pages__open", "get_weather", "functions.exec", "Üben", "7zip"] {
        let (whole, parts) = (tok.encode_text(&format!("assistant to={to}")), [tok.encode_text("assistant"), tok.encode_text(&format!(" to={to}"))].concat());
        println!("{whole:?} {:?}", whole.iter().map(|&t| gguf::text(&g.tokens, &[t])).collect::<Vec<_>>());
        assert_eq!(whole, parts, "{to}");
    }
}

/// The model's own tokens stand for its turn. What ends it is the template's, but for a turn that ends in a message's end already; and the
/// header of a message that the limit cut leaves.
#[test]
fn the_models_own_tokens_stand_for_its_turn() {
    let g = small();
    let tok = Tokenizer::new(&g);
    let turn = |written: &str, m: Message, next: Message| {
        let mut asked = vec![];
        let own = &mut |before: &[u32], _: &Message| {
            asked.push(before.len());
            Some(tok.encode(written))
        };
        let ids = render(&tok, &[say(Role::User, "a"), m, next], &[], effort(None).unwrap(), None, "2026-12-30", own).unwrap();
        assert_eq!(asked.len(), 1);
        assert!(gguf::text(&g.tokens, &ids[..asked[0]]).ends_with("<|start|>user<|message|>a<|eot|>"));
        gguf::text(&g.tokens, &ids[asked[0]..]).strip_suffix("<|start|>assistant").unwrap().to_string()
    };
    let (thought, call) = ("<|start|>assistant to=self<|message|>Hm.", "<|start|>assistant to=Read<|message|><atem:function_calls>..");
    let user = || say(Role::User, "c");
    let calls = || Message { calls: vec![Call { name: "Read".into(), arguments: "{}".into() }], ..say(Role::Assistant, "") };
    let answer = format!("{thought}<|eom|><|start|>assistant to=user<|message|>b ");
    let next = "<|start|>user<|message|>c<|eot|>";
    assert_eq!(turn(&answer, say(Role::Assistant, "b"), user()), format!("{answer}<|eot|>{next}"));
    // A thought alone is not the end of a turn, and a call is, but where the assistant goes on.
    let hm = || Message { reasoning: "Hm.".into(), ..say(Role::Assistant, "") };
    assert_eq!(turn(thought, hm(), user()), format!("{thought}<|eom|>{next}"));
    assert_eq!(turn(call, calls(), say(Role::Tool, "1")), format!("{call}<|eot|><|start|>tool Read<|message|><tool_output name=\"Read\">\n1\n</tool_output><|eot|>"));
    // Cut behind a message's end, in the header of the next, and in the first header, behind which there is nothing of the model's.
    for more in ["", "<|start|>", "<|start|>assistant to=Re"] {
        assert_eq!(turn(&format!("{thought}<|eom|>{more}"), hm(), user()), format!("{thought}<|eom|>{next}"), "{more}");
    }
    assert_eq!(turn("<|start|>assistant to", say(Role::Assistant, ""), user()), format!("<|start|>assistant to=user<|message|><|eot|>{next}"));
}

#[test]
fn efforts_and_schemas() {
    let of = |w: &str| effort(Some(w)).map(|e| (e.strength, e.thinks)).unwrap();
    assert_eq!(["none", "off", "minimal", "low", "medium", "high", "xhigh", "max"].map(of), [(8, false), (8, false), (8, true), (8, true), (32, true), (256, true), (512, true), (512, true)]);
    assert_eq!(effort(None), effort(Some("high")));
    assert!(effort(Some("lots")).unwrap_err().ends_with("not lots"));
    let of = |format: &str| schema(&Json::parse(format).unwrap()).map(|s| s.spaced());
    let open = Some(r#"{"a": 1}"#.to_string());
    assert_eq!(of(r#"{"type": "json_schema", "json_schema": {"name": "n", "schema": {"a": 1}}}"#), open); // OpenAI's
    assert_eq!(of(r#"{"type": "json_schema", "schema": {"a": 1}}"#), open); // Anthropic's
    assert_eq!(of(r#"{"type": "json_object", "schema": {"a": 1}}"#), open); // llama.cpp's
    for none in [r#"{"type": "json_object"}"#, r#"{"type": "text", "schema": {"a": 1}}"#, r#"{"type": "json_schema"}"#, r#"{"type": "json_schema", "json_schema": {"schema": null}}"#, "{}"] {
        assert_eq!(of(none), None, "{none}");
    }
}

/// A conversation that the server holds goes on with the day it began on, whatever day it is, and one that differs from it in anything else is another.
#[test]
fn a_conversation_keeps_its_day() {
    let g = small();
    let tok = Tokenizer::new(&g);
    let first = |text: &str| Message { pictures: vec![(0, [2, 1])], ..say(Role::User, text) };
    let on = |day: &str, asked: &str, held: &[u32]| {
        let messages = [first(asked), say(Role::Assistant, "b"), say(Role::User, "c")];
        render(&tok, &messages, &[], effort(None).unwrap(), None, day, &mut |before, _| Format::Muse.behind(&tok, held, before)).unwrap()
    };
    let begun = render(&tok, &[first("a")], &[], effort(None).unwrap(), None, "2026-12-30", &mut |_, _| None).unwrap();
    // A turn that the template would write otherwise.
    let held = [&begun[..begun.len() - 1 - "assistant".len()], &tok.encode("<|start|>assistant to=commentary<|message|>b")].concat();
    let same = on("2026-12-30", "a", &held);
    assert!(same.starts_with(&held));
    assert_eq!((on("2026-12-31", "a", &held), on("2027-11-08", "a", &held)), (same.clone(), same));
    for other in [on("2026-12-31", "A", &held), on("2026-12-31", "a", &[])] {
        assert!(gguf::text(&g.tokens, &other).contains("Current date: 2026-12-31.") && !other.starts_with(&held[held.len() - 9..]));
    }
}

/// More text than the context could hold is refused before it is tokenized, reckoned at the vocabulary's longest token.
#[test]
fn text_past_the_bound_is_refused() {
    let mut tok = Tokenizer::new(&small());
    tok.bound(200);
    let (most, _) = tok.most_text();
    let render = |n: usize| render(&tok, &[say(Role::User, &"7".repeat(n))], &[], effort(None).unwrap(), None, "2026-12-30", &mut |_, _| None);
    assert!(render(most / 2).is_ok());
    assert!(render(most).unwrap_err().starts_with(crate::prompt::TOO_LONG));
}

const READ: &str = r#"{"properties": {"path": {"type": "string"}, "limit": {"type": "integer"}, "any": {}, "either": {"anyOf": [{"type": "string"}, {"type": "number"}]}}}"#;
const WRITE: &str = r#"{"properties": {"path": {"type": "string"}, "content": {"type": "string"}, "cut_by_limit": {"type": "string"}}}"#;

fn tools() -> Vec<Tool> {
    vec![tool("Read", READ), tool("Write", WRITE)]
}

/// A reply read: its thinking, its text, its calls with their arguments as text.
#[derive(Clone, Debug, Default, PartialEq)]
struct Heard {
    reasoning: String,
    text: String,
    calls: Vec<(String, String)>,
}

impl Heard {
    fn hear(&mut self, events: Vec<Event>) {
        for e in events {
            match e {
                Event::Reasoning(t) => self.reasoning += &t,
                Event::Content(t) => self.text += &t,
                Event::Call(name) => self.calls.push((name, String::new())),
                Event::Arguments(t) => self.calls.last_mut().expect("arguments follow a call").1 += &t,
            }
        }
    }
}

fn heard(reasoning: &str, text: &str, calls: &[(&str, &str)]) -> Heard {
    Heard { reasoning: reasoning.into(), text: text.into(), calls: calls.iter().map(|(name, arguments)| (name.to_string(), arguments.to_string())).collect() }
}

/// A vocabulary with a reply in its tokens, one a byte, as the server hands them on, and a reader of it behind a prompt that ends so.
struct Reply {
    g: Gguf,
    tok: Tokenizer,
}

impl Reply {
    fn new() -> Reply {
        let g = small();
        let tok = Tokenizer::new(&g);
        Reply { g, tok }
    }

    fn reader(&self) -> Reader {
        Reader::new(&self.tok, &tools(), &self.tok.encode("<|eot|><|start|>assistant"))
    }

    fn push(&self, r: &mut Reader, id: u32) -> Vec<Event> {
        let Marks { eot, end, .. } = Marks::of(&self.tok);
        r.push(id, &gguf::bytes(&self.g.tokens, &[id]), id == eot || id == end)
    }

    /// The reply read to its end, or where no mark ends it to its limit.
    fn read(&self, reply: &str) -> Heard {
        self.read_with(&mut self.reader(), reply)
    }

    fn read_with(&self, r: &mut Reader, reply: &str) -> Heard {
        let mut h = Heard::default();
        self.tok.encode(reply).into_iter().for_each(|id| h.hear(self.push(r, id)));
        h.hear(r.rest());
        h
    }
}

/// A call's message as the model writes one.
fn call(name: &str, parameters: &[(&str, &str)]) -> String {
    let members: String = parameters.iter().map(|(key, value)| format!("<atem:parameter name=\"{key}\">{value}</atem:parameter>\n")).collect();
    format!("assistant to={name}<|message|><atem:function_calls>\n<atem:invoke name=\"{name}\">\n{members}</atem:invoke>\n</atem:function_calls>")
}

/// The whole of what a turn may hold, and what a program hears of it.
fn long() -> (String, Heard) {
    let reply = [
        " to=self<|message|>Look 🦈 it up.\n<|eom|><|start|>assistant to=commentary<|message|>I look.<|eom|><|start|>",
        &call("Read", &[("path", "日本 \"a\\b\"\n.txt"), ("limit", "12"), ("any", "[1, {\"k\": \"é\"}]"), ("either", "1.5"), ("more", "text")]),
        "<|eom|><|start|>",
        &call("Read", &[]),
        "<|eom|><|start|>assistant to=self<|message|>And now?<|eom|><|start|>",
        &call("Write", &[("path", "b"), ("content", "\n  two\nlines </atem:param {\"}\n")]),
        "<|eom|><|start|>assistant to=user<|message|>\nDone 🦊.\n<|eot|>",
    ].concat();
    let calls = [
        ("Read", "{\"path\":\"日本 \\\"a\\\\b\\\"\\n.txt\",\"limit\":12,\"any\":[1,{\"k\":\"é\"}],\"either\":1.5,\"more\":\"text\"}"),
        ("Read", "{}"),
        ("Write", "{\"path\":\"b\",\"content\":\"\\n  two\\nlines </atem:param {\\\"}\\n\"}"),
    ];
    (reply, heard("Look 🦈 it up.\n\n\nAnd now?", "I look.\n\n\nDone 🦊.\n", &calls))
}

#[test]
fn a_whole_reply() {
    let (reply, want) = long();
    let r = Reply::new();
    assert_eq!(r.read(&reply), want);
    let mut reader = r.reader();
    r.read_with(&mut reader, &reply);
    assert_eq!(reader.markup(), Default::default());
    // An answer that the prompt has opened, and headers without a name or without the whole of one.
    let mut reader = Reader::new(&r.tok, &tools(), &r.tok.encode("<|eot|><|start|>assistant to=user<|message|>"));
    assert_eq!(r.read_with(&mut reader, "Hello.<|eot|>"), heard("", "Hello.", &[]));
    for reply in ["<|message|>Hello.<|eot|>", " to=user<|message|>Hello.<|end_of_text|>", " to<|message|>Hello.<|eot|>", " to=user <|message|>Hello.<|eot|>"] {
        assert_eq!(r.read(reply), heard("", "Hello.", &[]), "{reply}");
    }
}

/// Two replies as the model wrote them (its IQ3_XXS file, the likeliest token each time, effort low, tools for the weather and for files): asked
/// for the weather of two cities, and for a file and a look at it. The second is shortened, in the thinking and in the file.
#[test]
fn what_the_model_wrote() {
    let r = Reply::new();
    let weather = " to=self<|message|>Need call get_weather for Lisbon and Oslo, days 0. Parallel.<|eom|><|start|>assistant to=commentary<|message|>Checking current weather in Lisbon and Oslo to compare them.<|eom|>\
        <|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Lisbon</atem:parameter>\n<atem:parameter name=\"days\">0</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>\
        <|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Oslo</atem:parameter>\n<atem:parameter name=\"days\">0</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>";
    let tools = [tool("get_weather", r#"{"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}"#)];
    let mut reader = Reader::new(&r.tok, &tools, &r.tok.encode("<|eot|><|start|>assistant"));
    let calls = [("get_weather", r#"{"city":"Lisbon","days":0}"#), ("get_weather", r#"{"city":"Oslo","days":0}"#)];
    assert_eq!(r.read_with(&mut reader, weather), heard("Need call get_weather for Lisbon and Oslo, days 0. Parallel.", "Checking current weather in Lisbon and Oslo to compare them.", &calls));
    assert_eq!(reader.markup(), Default::default());
    let file = " to=self<|message|>Write content: python script printing primes.\n\n<|eom|><|start|>assistant to=commentary<|message|>Writing primes.py to print the first ten primes, then I'll read it back to count its lines.<|eom|>\
        <|start|>assistant to=Write<|message|><atem:function_calls>\n<atem:invoke name=\"Write\">\n<atem:parameter name=\"path\">primes.py</atem:parameter>\n<atem:parameter name=\"content\">primes = []\nn = 2\nwhile len(primes) < 10:\n    if is_prime(n):\n        primes.append(n)\n    n += 1\n\nfor p in primes:\n    print(p)\n</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>";
    let written = r#"{"path":"primes.py","content":"primes = []\nn = 2\nwhile len(primes) < 10:\n    if is_prime(n):\n        primes.append(n)\n    n += 1\n\nfor p in primes:\n    print(p)\n"}"#;
    assert_eq!(r.read(file), heard("Write content: python script printing primes.\n\n", "Writing primes.py to print the first ten primes, then I'll read it back to count its lines.", &[("Write", written)]));
}

/// A reply cut at every token (here every byte, and every mark): what has come of its thinking and its text is there, up to the bytes of a
/// character that is not whole; nothing of a header or of a call's markup is; and a call's arguments read as JSON where the call is whole and
/// nowhere else. And however the text comes in tokens, the whole reply says the same.
#[test]
fn a_reply_cut_at_every_token() {
    let (reply, want) = long();
    let r = Reply::new();
    let ids = r.tok.encode(&reply);
    let (mut whole, mut before) = (vec![], Heard::default());
    for cut in 0..=ids.len() {
        let (mut reader, mut h) = (r.reader(), Heard::default());
        ids[..cut].iter().for_each(|&id| h.hear(r.push(&mut reader, id)));
        h.hear(reader.rest());
        let (so_far, calls) = (gguf::text(&r.g.tokens, &ids[..cut]), h.calls.len());
        let prefix = |part: &str, of: &str| of.starts_with(part.trim_end_matches('\u{fffd}'));
        assert!(prefix(&h.reasoning, &want.reasoning) && prefix(&h.text, &want.text), "{so_far}: {h:?}");
        for (k, (name, arguments)) in h.calls.iter().enumerate() {
            let read = Json::parse(arguments).is_ok();
            assert_eq!(read, k + 1 < calls || so_far.matches(END_CALLS).count() == calls, "{so_far}: {arguments}");
            assert!(*name == want.calls[k].0 && (read && *arguments == want.calls[k].1 || prefix(arguments, &want.calls[k].1)), "{so_far}: {arguments}");
        }
        assert!(h.reasoning.len() + 3 >= before.reasoning.len() && h.calls.len() >= before.calls.len(), "{so_far}");
        whole.push(h.calls.iter().filter(|c| Json::parse(&c.1).is_ok()).count());
        before = h;
    }
    assert!(whole.is_sorted() && whole.last() == Some(&3));

    let bytes: Vec<Vec<u8>> = ids.iter().map(|&id| gguf::bytes(&r.g.tokens, &[id])).collect();
    let marks = Marks::of(&r.tok);
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    for _ in 0..500 {
        let (mut reader, mut h, mut at) = (r.reader(), Heard::default(), 0);
        while at < ids.len() {
            (state ^= state << 13, state ^= state >> 7, state ^= state << 17);
            let most = ids[at..].iter().take_while(|&&id| id < marks.begin).count().min(1 + state as usize % 24);
            let joined: Vec<u8> = bytes[at..at + most.max(1)].concat();
            h.hear(reader.push(if most == 0 { ids[at] } else { 7 }, &joined, ids[at] == marks.eot));
            at += most.max(1);
        }
        assert_eq!(h, want);
    }
}

/// What stands where a header belongs and is none is the answer; a message under no name too; and what other control tokens give is nothing.
#[test]
fn a_reply_without_its_headers() {
    let r = Reply::new();
    let thought = " to=self<|message|>Hm.<|eom|>";
    for (reply, want) in [
        ("Hello.<|eot|>", heard("", "Hello.", &[])),
        (" to be, or not<|eot|>", heard("", " to be, or not", &[])),
        (&format!("{thought}Hello.<|eot|>"), heard("Hm.", "Hello.", &[])),
        (&format!("{thought}\n<|start|>assistant to=user<|message|>Hello.<|eot|>"), heard("Hm.", "Hello.", &[])),
        (&format!("{thought}<|message|>Hello.<|eot|>"), heard("Hm.", "Hello.", &[])),
        (&format!("{thought}<|start|>assistantHello.<|eot|>"), heard("Hm.", "Hello.", &[])),
        (&format!("{thought}<|start|>Hello.<|eot|>"), heard("Hm.", "Hello.", &[])),
        (&format!("{thought}<|eot|>"), heard("Hm.", "", &[])),
        (" to=self<|message|>Hm.<|start|>assistant to=user<|message|>Hello.<|eot|>", heard("Hm.", "Hello.", &[])), // no end before the next
        (" to=user<|message|>He<|message|>l<|image|>lo.<|begin_of_text|><|eot|>", heard("", "Hello.", &[])),
        (" to=", heard("", "", &[])),
        ("", heard("", "", &[])),
    ] {
        assert_eq!(r.read(reply), want, "{reply}");
    }
    // The bytes of a character that never becomes whole go out at its message's end.
    let mut reader = r.reader();
    r.tok.encode(" to=user<|message|>a").into_iter().for_each(|id| drop(r.push(&mut reader, id)));
    let shark = "🦈".as_bytes();
    assert_eq!((reader.push(0, &shark[..2], false), reader.answers()), (vec![], false));
    assert_eq!((reader.push(0, &shark[2..], false), reader.answers()), (vec![Event::Content("🦈".into())], true));
    reader.push(0, &shark[..1], false);
    assert_eq!(reader.rest(), [Event::Content("\u{fffd}".into())]);
}

/// The arguments of one call, read from the message's text, and whether the reply stands behind a whole call before its last mark.
fn arguments(message: &str) -> (Vec<(String, String)>, bool, crate::qwen::Markup) {
    let r = Reply::new();
    let (mut reader, mut h) = (r.reader(), Heard::default());
    r.tok.encode(message).into_iter().for_each(|id| h.hear(r.push(&mut reader, id)));
    let called = reader.called();
    h.hear(r.push(&mut reader, r.tok.special("<|eot|>")));
    if !h.text.is_empty() {
        h.calls.push(("text".into(), h.text));
    }
    (h.calls, called, reader.markup())
}

/// Values by the types of their parameters, as they are written: spaces count, and nothing in them is markup but their end.
#[test]
fn values() {
    let one = |key: &str, value: &str| {
        let (calls, called, markup) = arguments(&format!(" to=Read{}", call("", &[(key, value)]).split_once("to=").unwrap().1.replace("name=\"\"", "name=\"Read\"")));
        assert!(called && markup == Default::default() && calls.len() == 1 && calls[0].0 == "Read", "{calls:?}");
        calls[0].1.strip_prefix(&format!("{{\"{key}\":")).and_then(|v| v.strip_suffix('}')).unwrap_or_else(|| panic!("{calls:?}")).to_string()
    };
    for (key, written, read) in [
        ("path", " a b ", r#"" a b ""#),
        ("path", "\n", r#""\n""#),
        ("path", "", r#""""#),
        ("path", "12", r#""12""#),
        ("path", "< |eot|> &amp; <b>", r#""< |eot|> &amp; <b>""#),
        ("limit", "12", "12"),
        ("limit", " 12 ", "12"),
        ("limit", "many", r#""many""#),
        ("any", "true", "true"),
        ("any", "None", "null"),
        ("any", "[1, 2", r#""[1, 2""#),
        ("either", "7", "7"),
        ("either", "true", r#""true""#),
        ("unknown", r#"{"a": [1]}"#, r#"{"a":[1]}"#),
        ("unknown", "words", r#""words""#),
    ] {
        assert_eq!(one(key, written), read, "{key}: {written:?}");
    }
}

/// Blocks that are not as the template writes them.
#[test]
fn blocks_of_other_shapes() {
    let tag = |name: &str| format!("<atem:invoke name=\"{name}\">\n<atem:parameter name=\"path\">a</atem:parameter>\n");
    let (end, a) = ("</atem:invoke>\n</atem:function_calls>", r#"{"path":"a"}"#);
    let of = |name: &str, arguments: &str| vec![(name.to_string(), arguments.to_string())];
    let read = |to: &str, block: &str| arguments(&format!(" to={to}<|message|>{block}"));
    // Without the block's tags or the call's end, with text around them, two calls in one block.
    for (block, called) in [(format!("{}{end}", tag("Read")), true), (format!("{CALLS}{}</atem:function_calls>", tag("Read")), true), (tag("Read"), false), (format!("{}</atem:invoke>", tag("Read")), false)] {
        assert_eq!(read("Read", &block), (of("Read", a), called, Default::default()), "{block}");
    }
    let two = read("Read", &format!("{CALLS}\n{}</atem:invoke>\n{}{end}", tag("Read"), tag("Write")));
    assert_eq!(two, ([of("Read", a), of("Write", a)].concat(), true, Default::default()));
    let odd = read("Read", &format!("I read.\n{CALLS}\n{} and {end}", tag("Read")));
    assert_eq!((odd.0, odd.1, odd.2.skipped), (of("Read", a), true, 2));
    // The tool: that of the tag; of the header where no such tool is declared, but one of the header's name is.
    for (to, name, tool) in [("Read", "Write", "Write"), ("tool", "Read", "Read"), ("Read", "read", "Read"), ("Read", "", "Read"), ("Other", "other", "other"), ("a", "a&lt;b&gt;&amp;lt;&quot;&#39;", "a<b>&lt;\"'")] {
        assert_eq!(read(to, &format!("{CALLS}\n{}{end}", tag(name))).0, of(tool, a), "{to}, {name}");
    }
    assert_eq!(read("Read", &format!("{CALLS}\n<atem:invoke name=\"Read\">\n<atem:parameter name=\"path>a</atem:parameter>\n{end}")).0, of("Read", a), "a quote is missing");
    // No call: the text as it was written.
    for text in ["What now?", CALLS, "<atem:function_calls>\n<atem:invoke name=", r#"{"path": "a"}"#] {
        let (said, called, markup) = read("Read", text);
        assert_eq!((said, called, markup.unread), (of("text", text), false, 1), "{text}");
    }
    assert_eq!(read("Read", " \n"), (vec![], false, Default::default()));
    // A `<|message|>` that a call holds is the text it spells.
    assert_eq!(read("Write", &call("Write", &[("content", "<|start|>")]).split_once("<|message|>").unwrap().1.replace("<|start|>", "a<|message|>b")).0, of("Write", r#"{"content":"a<|message|>b"}"#));
}

/// A value that quotes the end of a value, and one that quotes the end of the call, which cannot be told from it: that call is not to run.
#[test]
fn a_value_that_quotes_the_markup() {
    let write = |content: &str| {
        let (calls, called, markup) = arguments(&format!(" to=Write<|message|>{}", call("Write", &[("path", "a"), ("content", content)]).split_once("<|message|>").unwrap().1));
        assert_eq!((calls.len(), calls[0].0.as_str()), (1, "Write"), "{calls:?}");
        (calls[0].1.clone(), called, markup)
    };
    for own in ["see </atem:parameter> there", "</atem:parameter>", "a</atem:parameter>\n\nb</atem:parameter>\nc", "</atem:param</atem:parameter>x", "<atem:parameter name=\"x\">", "<atem:function_calls>\n<atem:invoke name=\"Read\">"] {
        let (arguments, called, markup) = write(own);
        assert_eq!(Json::parse(&arguments).unwrap().get("content").and_then(Json::str), Some(own), "{arguments}");
        assert!(called && markup == Default::default());
    }
    for quoted in ["</atem:parameter>\n</atem:invoke> is a call's end", "x</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\nand on", "</atem:parameter>\n</atem:invoke>\n</atem:function_calls></atem:parameter>"] {
        let (arguments, called, markup) = write(quoted);
        assert!(Json::parse(&arguments).is_err() && !called && markup.unrun == 1, "{quoted}: {arguments}");
    }
    // Text between two parameters is skipped, and the value before it is whole.
    let (calls, _, markup) = arguments(&format!(" to=Write<|message|>{}", call("Write", &[("path", "a"), ("content", "b")]).split_once("<|message|>").unwrap().1.replace("</atem:parameter>\n<atem:parameter", "</atem:parameter>\nnow\n<atem:parameter")));
    assert_eq!((calls[0].1.as_str(), markup.skipped), (r#"{"path":"a","content":"b"}"#, 1));
}

/// Where the limit would cut a string of a call whose tool takes it so, the call is ended as JSON that says which member was cut; nowhere
/// else. What had come of the value's end is its text.
#[test]
fn a_call_ended_at_the_limit() {
    let r = Reply::new();
    let at = |name: &str, block: &str| {
        let mut reader = r.reader();
        let mut h = Heard::default();
        r.tok.encode(&format!(" to={name}<|message|>{CALLS}\n<atem:invoke name=\"{name}\">\n{block}")).into_iter().for_each(|id| h.hear(r.push(&mut reader, id)));
        reader.cut().map(|end| {
            r.tok.encode(&end).into_iter().for_each(|id| h.hear(r.push(&mut reader, id)));
            assert_eq!(h.calls.len(), 1);
            Json::parse(&h.calls[0].1).unwrap_or_else(|e| panic!("{e}: {h:?}")).spaced()
        })
    };
    let open = |key: &str, value: &str| format!("<atem:parameter name=\"{key}\">{value}");
    for (value, read) in [("x\n", "x\\n"), ("", ""), ("x</atem:par", "x</atem:par"), ("a</atem:parameter> b", "a</atem:parameter> b")] {
        let said = at("Write", &(open("path", "a</atem:parameter>\n") + &open("content", value)));
        // (An end of the value's own that nothing tells yet stays open.)
        let want = (!value.contains(END_PARAMETER)).then(|| format!(r#"{{"path": "a", "content": "{read}", "cut_by_limit": "content"}}"#));
        assert_eq!(said, want, "{value}");
        assert_eq!(at("Read", &open("path", value)), None, "a tool that does not take it");
    }
    for elsewhere in ["", "<atem:para", "<atem:parameter name=\"pa", &open("other", "a"), &open("path", "a</atem:parameter>"), &open("path", "a</atem:parameter>\n</atem:invoke>")] {
        assert_eq!(at("Write", elsewhere), None, "{elsewhere}");
    }
    // Inside a character there is no place for it.
    let mut reader = r.reader();
    r.tok.encode(&format!(" to=Write<|message|><atem:invoke name=\"Write\">{}", open("path", "a"))).into_iter().for_each(|id| drop(r.push(&mut reader, id)));
    assert!(reader.cut().is_some());
    reader.push(0, &"🦈".as_bytes()[..3], false);
    assert_eq!(reader.cut(), None);
}

/// What the server asks between two tokens.
#[test]
fn where_a_reply_stands() {
    let r = Reply::new();
    let at = |reply: &str| {
        let mut reader = r.reader();
        r.tok.encode(reply).into_iter().for_each(|id| drop(r.push(&mut reader, id)));
        (reader.thinking(), reader.answers(), reader.called())
    };
    assert_eq!(at(""), (false, false, false));
    assert_eq!(at(" to=self"), (false, false, false));
    assert_eq!(at(" to=self<|message|>"), (true, false, false));
    assert_eq!(at(" to=self<|message|>a<|eom|>"), (false, false, false));
    assert_eq!(at(" to=commentary<|message|>"), (false, true, false));
    let whole = format!(" to=Read<|message|>{}", call("Read", &[("path", "a")]).split_once("<|message|>").unwrap().1);
    assert_eq!(at(&whole), (false, false, true));
    assert_eq!(at(&whole[..whole.len() - 1]), (false, false, false));
    assert_eq!(at(&format!("{whole}<|eom|>")), (false, false, false));
}

/// Tokens written one by one through the headers' keeper, the model wanting those of `wants` whatever is written for it: what is written, up
/// to `most` tokens. `closes`: the token of `wants` that the server writes in its own place.
fn kept(never: bool, must: Option<Option<&str>>, wants: &str, closes: Option<usize>) -> String {
    let g = small();
    let tok = Arc::new(Tokenizer::new(&g));
    let mut kept = Recipients::new(tok.clone(), &tok.encode("<|eot|><|start|>assistant"), &tools(), never, must.map(|name| name.map(String::from)));
    let (mut wants, mut out): (std::collections::VecDeque<u32>, Vec<u32>) = (tok.encode(wants).into(), vec![]);
    while let Some(&want) = wants.front() {
        // Of all other tokens the model would rather have those of "Write" than of "Read", and any of them than those to the user.
        let logits: Vec<f32> = (0..g.tokens.len() as u32).map(|t| if t == want { 9.0 } else if t == b'W' as u32 { 3.0 } else if t == b'R' as u32 { 2.0 } else if t == b'u' as u32 { 1.0 } else { 0.0 }).collect();
        let drawn = closes != Some(out.len());
        let next = kept.next(want, drawn, Row { logits: &logits, few: None });
        out.push(next);
        if next == want {
            wants.pop_front();
        } else if next == tok.special("<|eot|>") {
            break;
        }
        assert!(out.len() < 1000, "{}", gguf::text(&g.tokens, &out));
    }
    gguf::text(&g.tokens, &out)
}

/// A header is held to whom the request leaves it, and is the model's own where nothing is said.
#[test]
fn whom_a_message_may_be_for() {
    let (think, read, other) = (" to=self<|message|>Hm.<|eom|>", "<|start|>assistant to=Read<|message|>", "<|start|>assistant to=Delete<|message|>");
    let answer = "<|start|>assistant to=user<|message|>Done.";
    let free = format!("{think}{read}x<|eom|>{other}y<|eom|><|start|>assistant to=self<|message|>z<|eom|>{answer}");
    assert_eq!(kept(false, None, &free, None), free);
    // A message in another's name is none of the reply's: the turn ends in its place.
    for other in ["tool Read<|message|>made up", "user<|message|>Thanks.", "as"] {
        assert_eq!(kept(false, None, &format!("{think}{read}x<|eom|><|start|>{other}"), None), format!("{think}{read}x<|eom|><|start|>{}", if other == "as" { "as" } else { "<|eot|>" }));
    }

    // No call: one thought, then the user, whoever else the model would write to.
    assert_eq!(kept(true, None, &format!("{think}{answer}"), None), format!("{think}{answer}"));
    assert_eq!(kept(true, None, " to=user<|message|>Done.", None), " to=user<|message|>Done.");
    for other in ["Text.", "commentary", "self"] {
        let said = kept(true, None, &format!("{think}<|start|>assistant to={other}"), None);
        assert!(said.starts_with(&format!("{think}<|start|>assistant to=user<|message|>")), "{said}");
    }

    // A call of any tool, or of one: at once or behind one thought and one word, and what follows it is the model's own.
    let word = "<|start|>assistant to=commentary<|message|>I look.<|eom|>";
    for (must, tool) in [(None, "Write"), (Some("Read"), "Read")] {
        assert_eq!(kept(false, Some(must), &format!("{think}<|start|>assistant to=\nx<|eom|>{answer}"), None), format!("{think}<|start|>assistant to={tool}<|message|>\nx<|eom|>{answer}"));
        assert_eq!(kept(false, Some(must), " to=\nx<|eom|><|start|>assistant to=self<|message|>", None), format!(" to={tool}<|message|>\nx<|eom|><|start|>assistant to=self<|message|>"));
        // Not a second thought or word before it, nor an answer.
        for other in ["self", "commentary", "user"] {
            assert_eq!(kept(false, Some(must), &format!("{think}{word}<|start|>assistant to={other}"), None), format!("{think}{word}<|start|>assistant to={tool}<|message|>{other}"));
        }
    }
    assert_eq!(kept(false, Some(None), &format!("{think}{read}x"), None), format!("{think}{read}x"));

    // The server closes the thinking: the model's next message is no thought, and may be any other.
    let closed = think.len() - "<|eom|>".len() - "<|message|>".len() + 1;
    for next in [read, answer, "<|start|>assistant to=commentary<|message|>"] {
        assert_eq!(kept(false, None, &format!("{think}{next}"), Some(closed)), format!("{think}{next}"));
    }
    assert_eq!(kept(false, None, &format!("{think}<|start|>assistant to=self"), Some(closed)), format!("{think}<|start|>assistant to=Write<|message|>self"));
    // Inside a message everything is the model's, and so is a header that the prompt has ended.
    let g = small();
    let tok = Arc::new(Tokenizer::new(&g));
    let mut ended = Recipients::new(tok.clone(), &tok.encode("<|start|>assistant to=user<|message|>"), &[], true, None);
    assert_eq!(ended.next(b'x' as u32, true, Row { logits: &[], few: None }), b'x' as u32);
}
