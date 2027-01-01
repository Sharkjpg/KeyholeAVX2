//! Rendering a conversation into the tokens of a prompt, as Muse Glimmer's chat template renders it.

use super::*;
use crate::json::Json;
use crate::prompt::Prompt;
use crate::server::conversation::{Call, Message, Role, Tool};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// The first lines of the system message, before the day.
const FIRST: &str = "You are an open source large language model trained by Meta Superintelligence Labs

Knowledge cutoff: 2026-02-28.";

/// What stands before the tools' declarations, a line each, and behind them.
const TOOLS: &str = r#"In this environment you have access to a set of tools you can use to answer the user's question.

You can invoke a function by writing a "<atem:function_calls>" block like the following:
<atem:function_calls>
<atem:invoke name="$FUNCTION_NAME">
<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
...
</atem:invoke>
</atem:function_calls>

String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
Here are the functions available in JSONSchema format:
// Tool metadata
{"name": "", "description": ""}
// Function schemas"#;
const EXAMPLES: &str = r#"

Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:
(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)

to=example_tool_name_1.example_function_name_1

<atem:function_calls>
<atem:invoke name="example_tool_name_1.example_function_name_1">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
</atem:invoke>
</atem:function_calls>

to=example_tool_name_2.example_function_name_2

<atem:function_calls>
<atem:invoke name="example_tool_name_2.example_function_name_2">
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines
</atem:parameter>
<atem:parameter name="example_parameter_3">value_3</atem:parameter>
</atem:invoke>
</atem:function_calls>

Tool Use Constraints:
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message."#;

/// Whom a message may be for: what stands before the tools' line, that line where there are tools, and what stands behind it.
const RECIPIENTS: &str = r#"Use the appropriate recipient for each message:

- "self": private reasoning and tool planning.
- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
"#;
const TOOL_LINE: &str = "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
const USER_LINE: &str = r#"- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.

# Valid recipients: "self", "commentary", "#;

/// How much a reply is to think: the strength that the prompt names, and whether it may think where it has no tools.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Effort {
    pub strength: usize,
    pub thinks: bool,
}

/// The template's strength for an API's word: low, medium, high and xhigh are the template's own. (Its default is xhigh; a request that says
/// nothing gets high.)
pub fn effort(word: Option<&str>) -> Result<Effort, String> {
    let strength = match word {
        Some("none" | "off" | "minimal" | "low") => 8,
        Some("medium") => 32,
        None | Some("high") => 256,
        Some("xhigh" | "max") => 512,
        Some(w) => return Err(format!("the reasoning effort is none, minimal, low, medium, high, xhigh or max, not {w}")),
    };
    Ok(Effort { strength, thinks: !matches!(word, Some("none" | "off")) })
}

/// The JSON schema an answer is to match, for which the template has a place in the system message, out of a request's `response_format` (or
/// Anthropic's `output_config.format`, which holds the schema without a level between). None for an answer in text, or in JSON of any shape.
pub fn schema(format: &Json) -> Option<&Json> {
    let json = matches!(format.get("type").and_then(Json::str), Some("json_schema" | "json_object"));
    format.get("json_schema").unwrap_or(format).get("schema").filter(|s| json && matches!(s, Json::Object(_)))
}

/// The conversations whose day is remembered, and for how long each is: one that goes on longer is read anew once a day.
const DAYS: usize = 64;
const KEPT: Duration = Duration::from_secs(24 * 3600);

/// A conversation, by a hash of all that is said up to its first question, with the day of that question and when it was asked.
pub(super) type Day = (u64, String, Instant);

/// The day that the prompts of a conversation name: that of its first question, for `KEPT` from then on.
pub fn day(messages: &[Message]) -> String {
    static KNOWN: Mutex<Vec<Day>> = Mutex::new(vec![]);
    day_among(&mut KNOWN.lock().unwrap(), messages, crate::tokenizer::today(), Instant::now())
}

/// `day` by the conversations `known`, where it is `today`; the one asked for last goes behind the others.
pub(super) fn day_among(known: &mut Vec<Day>, messages: &[Message], today: String, now: Instant) -> String {
    let asked = messages.iter().position(|m| m.role == Role::User).map_or(messages.len(), |at| at + 1);
    let mut hash = DefaultHasher::new();
    messages[..asked].iter().for_each(|m| (m.role as u8, &m.content).hash(&mut hash));
    let key = hash.finish();
    let before = known.iter().position(|k| k.0 == key).map(|at| known.remove(at));
    // One without an answer begins now, whatever began with the same words before.
    let goes_on = messages.iter().any(|m| m.role == Role::Assistant);
    let (key, day, asked) = before.filter(|k| goes_on && now - k.2 < KEPT).unwrap_or((key, today, now));
    known.push((key, day.clone(), asked));
    if known.len() > DAYS {
        known.remove(0);
    }
    day
}

/// A name in a header, which is one line.
fn header(name: &str) -> String {
    esc(name).replace(['\r', '\n'], " ")
}

/// A name in a tag.
fn attribute(name: &str) -> String {
    header(name).replace('&', "&amp;").replace('"', "&quot;").replace('\'', "&#39;").replace('<', "&lt;").replace('>', "&gt;")
}

/// A tool's declaration, on a line of its own. A schema that says nothing of parameters beside its own is told to have none.
fn declared(t: &Tool) -> String {
    let parameters = match &t.parameters {
        Json::Object(members) if !members.is_empty() && t.parameters.get("additionalProperties").is_none() => {
            let schema = t.parameters.spaced();
            format!("{}, \"additionalProperties\": false}}", &schema[..schema.len() - 1])
        }
        given if given.truthy() => given.spaced(),
        _ => r#"{"type": "object", "properties": {}, "additionalProperties": false}"#.into(),
    };
    let quoted = |text: &str| esc(&Json::from(text).spaced());
    format!("\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}", quoted(&t.name), quoted(&t.description), esc(&parameters))
}

/// The system message: the model's own first lines, `day`, what the caller's system message `own` says, the tools, the schema of the answer,
/// the strength of the thinking unless the caller names one, and whom a message may be for.
fn system(own: &str, tools: &[Tool], effort: Effort, schema: Option<&Json>, day: &str) -> String {
    let words = [("Reasoning effort", "Reasoning strength"), ("Reasoning Effort", "Reasoning Strength"), ("reasoning effort", "reasoning strength"), ("REASONING EFFORT", "REASONING STRENGTH")];
    let own = words.iter().fold(esc(own), |text, (from, to)| text.replace(from, to));
    let named = own.to_lowercase().contains("reasoning strength:");
    let mut parts = vec![FIRST.to_string(), format!("Current date: {day}.")];
    if !own.is_empty() {
        parts.push(own);
    }
    if !tools.is_empty() {
        parts.push(format!("{TOOLS}{}{EXAMPLES}", tools.iter().map(declared).collect::<String>()));
    }
    if let Some(schema) = schema {
        parts.push(format!("In your final response to the user's latest message the output must adhere to the following json schema: {}", esc(&schema.spaced())));
    }
    if !named {
        parts.push(format!("Reasoning strength: {}.", effort.strength));
    }
    parts.push(match tools.first() {
        None => format!("{RECIPIENTS}{USER_LINE}\"user\"."),
        Some(first) => format!("{RECIPIENTS}{TOOL_LINE}{USER_LINE}\"[func_name] (e.g., {})\", \"user\".", header(&first.name)),
    });
    parts.join("\n\n")
}

/// A call's block: a value that is text stands as it is, any other as JSON.
fn block(call: &Call) -> String {
    let members = match Json::parse(&call.arguments) {
        Ok(Json::Object(members)) => members,
        _ => vec![],
    };
    let mut text = format!("{CALLS}\n{INVOKE}{}\">\n", attribute(&call.name));
    for (key, value) in &members {
        let value = value.str().map_or_else(|| value.spaced(), str::to_string);
        text += &format!("{PARAMETER}{}\">{}{END_PARAMETER}\n", attribute(key), esc(&value));
    }
    text + END_INVOKE + "\n" + END_CALLS
}

/// What ends an assistant's message: the turn goes on behind a thought alone, and behind calls that another message of the assistant's
/// follows.
fn end(m: &Message, next: Option<&Message>, marks: Marks) -> u32 {
    let goes_on = match m.calls.is_empty() {
        true => m.content.is_empty() && !m.reasoning.is_empty(),
        false => next.is_some_and(|next| next.role == Role::Assistant),
    };
    if goes_on { marks.eom } else { marks.eot }
}

/// A turn of the model's own without the header at its end of a message that was not begun when the limit came; None where nothing else is
/// of it.
fn begun(mut turn: Vec<u32>, marks: Marks) -> Option<Vec<u32>> {
    if let Some(at) = turn.iter().rposition(|&t| t == marks.start).filter(|&at| !turn[at..].contains(&marks.message)) {
        turn.truncate(at);
    }
    (!turn.is_empty()).then_some(turn)
}

/// A message: its header, its text, the mark that ends it.
fn message(p: &mut Prompt, marks: Marks, header: &str, text: &str, end: u32) {
    p.mark(marks.start);
    p.text(header);
    p.mark(marks.message);
    p.text(text);
    p.mark(end);
}

/// A message that may hold pictures, each where it stands: what `m` says between `before` and `behind`.
fn shown(p: &mut Prompt, marks: Marks, header: &str, [before, behind]: [&str; 2], m: &Message) {
    p.mark(marks.start);
    p.text(header);
    p.mark(marks.message);
    p.text(before);
    let mut from = 0;
    for &(at, [nx, ny]) in &m.pictures {
        p.text(&esc(&m.content[from..at]));
        let [begin, patch, end] = PICTURE_MARKS.map(|name| p.tok.special(name));
        p.marks([begin].into_iter().chain(std::iter::repeat_n(patch, nx * ny)).chain([end]));
        from = at;
    }
    p.text(&esc(&m.content[from..]));
    p.text(behind);
    p.mark(marks.eot);
}

/// Whether the model wrote a picture's mark into a turn of its own, which nothing forbids it: no picture stands there, and a prompt whose marks are not
/// its pictures' is refused (`server/pictures.rs`), so that every further request of that conversation would be. Such a turn is written from its text.
fn marked(tok: &Tokenizer, turn: &[u32]) -> bool {
    PICTURE_MARKS.iter().filter_map(|name| tok.id(name)).any(|mark| turn.contains(&mark))
}

/// An assistant's message as the model would have written it: the thinking, the text, the calls. Text before a call is told on the way.
fn assistant(p: &mut Prompt, marks: Marks, m: &Message, end: u32) {
    let mut parts = vec![];
    if !m.reasoning.is_empty() {
        parts.push(("self".to_string(), esc(&m.reasoning)));
    }
    if !m.content.is_empty() || m.calls.is_empty() && m.reasoning.is_empty() {
        parts.push((if m.calls.is_empty() { "user" } else { "commentary" }.to_string(), esc(&m.content)));
    }
    parts.extend(m.calls.iter().map(|call| (header(&call.name), block(call))));
    let last = parts.len() - 1;
    for (i, (to, text)) in parts.iter().enumerate() {
        message(p, marks, &format!("assistant to={to}"), text, if i == last { end } else { marks.eom });
    }
}

/// The conversation as the template renders it, up to where the model starts writing. `schema`: what an answer in JSON is to match (`schema`);
/// `day`: the day that the prompt names (`day`). A tool's result names its tool by the call it answers (`Message::calls`).
///
/// `own` may give, for an assistant's message and the tokens before it, the tokens the model wrote for that turn from its first `<|start|>`
/// on: they stand in for the template's rendering of the message.
pub fn render(tok: &Tokenizer, messages: &[Message], tools: &[Tool], effort: Effort, schema: Option<&Json>, day: &str, own: &mut dyn FnMut(&[u32], &Message) -> Option<Vec<u32>>) -> Result<Vec<u32>, String> {
    tok.render_begins(); // a conversation's texts are most often those of the render before (`encode_text_kept`)
    let (mut p, marks) = (Prompt::new(tok), Marks::of(tok));
    let (first, rest) = match messages.split_first().filter(|(m, _)| matches!(m.role, Role::System | Role::Developer)) {
        Some((first, rest)) => (first.content.as_str(), rest),
        None => ("", messages),
    };
    p.mark(marks.begin);
    message(&mut p, marks, "system", &system(first, tools, effort, schema, day), marks.eot);
    let mut asked: &[Call] = &[]; // the last calls, but for those that a result has answered
    for (i, m) in rest.iter().enumerate() {
        match m.role {
            Role::System => message(&mut p, marks, "system", &esc(&m.content), marks.eot),
            Role::Developer => message(&mut p, marks, "developer", &esc(&m.content), marks.eot),
            Role::User => shown(&mut p, marks, "user", ["", ""], m),
            Role::Assistant => {
                asked = &m.calls;
                let end = end(m, rest.get(i + 1), marks);
                // A mark ended what stands before, so no text waits to be tokenized.
                match own(&p.ids, m).filter(|turn| !marked(tok, turn)).and_then(|turn| begun(turn, marks)) {
                    Some(turn) => {
                        let ended = turn.last() == Some(&marks.eom);
                        p.ids.extend(turn);
                        if !ended {
                            p.mark(end);
                        }
                    }
                    None => assistant(&mut p, marks, m, end),
                }
            }
            Role::Tool => {
                let next = asked.split_first();
                asked = next.map_or(&[], |(_, others)| others);
                let name = m.calls.first().or(next.map(|(call, _)| call)).map_or("tool", |call| call.name.as_str());
                shown(&mut p, marks, &format!("tool {}", header(name)), [&format!("<tool_output name=\"{}\">\n", attribute(name)), "\n</tool_output>"], m);
            }
        }
    }
    p.mark(marks.start);
    if effort.thinks || !tools.is_empty() {
        p.text("assistant");
    } else {
        p.text("assistant to=user");
        p.mark(marks.message);
    }
    p.done()
}
