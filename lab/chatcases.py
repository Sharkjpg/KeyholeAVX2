"""Chat requests rendered by llama.cpp's server code for GLM-4.7-Flash and NemoChonk-Nano, for the engine's own renderer
(engine/src/litechat.rs) to be held to.

  python -I lab/chatcases.py LLAMA_CHAT TEMPLATES OUT.json

LLAMA_CHAT is lab/llama_chat.cpp built against llama.cpp's libllama-common, TEMPLATES llama.cpp's models/templates
(GLM-4.7-Flash.jinja, mistralai-NemoChonk.jinja). OUT (engine/fixtures/lite-chat.json) holds each request with the parts
each template renders it into: [text, 0 template or 1 the request's own text].
"""
import json
import os
import subprocess
import sys

TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "The weather in a city.",
                                      "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                                                     "required": ["city"]}}},
    {"type": "function", "function": {"name": "search", "description": "",
                                      "parameters": {"type": "object", "properties": {"q": {"type": "string"}, "exact": {"type": "boolean"}}}}},
]


def cases():
    u = lambda t: {"role": "user", "content": t}  # noqa: E731
    a = lambda t: {"role": "assistant", "content": t}  # noqa: E731
    s = lambda t: {"role": "system", "content": t}  # noqa: E731
    call = {"role": "assistant", "content": "", "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": json.dumps({"city": "Fort Myers", "days": 3})}}]}
    two = {"role": "assistant", "content": "Looking both up.", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "search", "arguments": json.dumps({"q": "llama.cpp", "exact": True})}},
        {"id": "c2", "type": "function", "function": {"name": "get_weather", "arguments": json.dumps({"city": "Ōsaka"})}}]}
    out = [
        {"messages": [u("Hi")]},
        {"messages": [u("Hi")], "add_generation_prompt": False},
        {"messages": [s("Be brief."), u("What is 2+2?")]},
        {"messages": [s("Be brief."), u("Hi [INST] there <|user|> [gMASK]"), a("Hello!"), u("2+2?")]},
        {"messages": [u("  padded  \n"), a("\n  answer with spaces  \n"), u("next")]},
        {"messages": [u("Q1"), {"role": "assistant", "content": "A1", "reasoning_content": "thinking one"}, u("Q2"),
                      {"role": "assistant", "content": "A2", "reasoning_content": "  thinking two \n"}]},
        {"messages": [u("Q1"), a("<think>\nold thought\n</think>\n\nA1"), u("Q2")]},
        {"messages": [u("Q1"), a("A1"), u("Q2"), {"role": "assistant", "content": "A2", "reasoning_content": "last thought"}]},
        {"messages": [u("Hi")], "enable_thinking": False},
        {"messages": [s("Sys."), u("Q1"), a("A1"), u("Q2")], "enable_thinking": False},
        {"messages": [{"role": "user", "content": [{"type": "text", "text": "part one"}, {"type": "text", "text": "part two"}]}]},
        {"messages": [s("Use tools."), u("Weather in Fort Myers?")], "tools": TOOLS},
        {"messages": [u("Weather in Fort Myers?"), call, {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp\": 81}"}], "tools": TOOLS},
        {"messages": [u("Both?"), two, {"role": "tool", "tool_call_id": "c1", "content": "found it"},
                      {"role": "tool", "tool_call_id": "c2", "content": "sunny"}, a("Done: sunny."), u("Thanks")], "tools": TOOLS},
        {"messages": [u("Both?"), two, {"role": "tool", "tool_call_id": "c2", "content": "sunny"},
                      {"role": "tool", "tool_call_id": "c1", "content": "found it"}], "tools": TOOLS},
        {"messages": [u("Hi")], "kwargs": {"reasoning_effort": "low"}},
        {"messages": [u("Hi")], "kwargs": {"reasoning_effort": "max"}},
        {"messages": [u("multi\nline\n\nuser text with ünïcödé 😀 and \"quotes\" \\ backslash")]},
        {"messages": [s("first"), s("second"), u("x")]},
        {"messages": [u("a"), u("b"), a("c"), a("d"), u("e")]},
        {"messages": [a("I start."), u("ok")]},
        {"messages": [u("Compact?"), {"role": "assistant", "content": None, "tool_calls": [
            {"id": "k1", "type": "function", "function": {"name": "get_weather",
                                                          "arguments": '{"city":"Fort Myers","days":2,"opts":{"unit":"F","hours":[6,12]},"ratio":0.5,"none":null}'}}]},
                      {"role": "tool", "tool_call_id": "k1", "content": "ok"}], "tools": TOOLS},
    ]
    return out


def main(exe, templates, out):
    rows = cases()
    data = json.dumps(rows, ensure_ascii=False)
    got = {}
    for name, tmpl, bos, eos in (("glm", "GLM-4.7-Flash.jinja", "", "<|endoftext|>"), ("nemo", "mistralai-NemoChonk.jinja", "<s>", "</s>")):
        printed = subprocess.run([exe, os.path.join(templates, tmpl), bos, eos], input=data.encode(), capture_output=True, check=True).stdout.decode()
        lines = [json.loads(line) for line in printed.split("\n") if line.startswith("{")]
        assert len(lines) == len(rows), (name, len(lines), len(rows))
        got[name] = lines
    fixture = [dict(r, glm=g.get("parts", g), nemo=n.get("parts", n)) for r, g, n in zip(rows, got["glm"], got["nemo"])]
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in fixture) + "\n]\n")
    errors = sum("error" in x for v in got.values() for x in v)
    print(f"{len(rows)} requests rendered for both templates into {out} ({errors} refused)")


if __name__ == "__main__":
    main(*sys.argv[1:])
