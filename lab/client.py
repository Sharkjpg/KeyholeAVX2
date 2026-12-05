"""What does a coding client send to a model, and does it accept what we send back?

    python lab/client.py record OUT_DIR [--port 8089] [--call NAME JSON [--cut-call] [--call-stop REASON]] [--think TEXT] [--too-long]
                                [--tokenizer MODEL.gguf] [--per-message N] [--window N] [--reads DIR] [--summary FILE] [--output-room] [--cut-at N]
    python lab/client.py show OUT_DIR

`record` stands in for Anthropic's Messages API on 127.0.0.1 without any model. It writes every
request to OUT_DIR/NNN.json (keys and tokens left out) and answers in the API's shapes: a counted
size for /v1/messages/count_tokens, and for /v1/messages the text "ok", streamed if asked. With
`--call NAME JSON` a conversation that holds no tool result yet is answered with a call of that tool
instead, so the client's next request shows what it makes of our calls; with `--cut-call` JSON may be
arguments cut off (`{"file_path": "a.tx`), streamed as they are, and `--call-stop REASON` is that reply's
stop reason (`tool_use` unless given; `max_tokens` as a reply cut by its limit): what the client does with a
call whose input does not parse. With `--think TEXT` every
reply starts with a thinking block of that text, to see whether the client sends it back. With
`--too-long` a conversation that holds a tool result is refused as the API refuses one too long for
the model's context (400, "prompt is too long"). `show` prints the size of every recorded request.

For sessions that grow until the client compacts them: `--tokenizer MODEL.gguf` counts every request with
the model's own tokenizer (`engine tokens`, pieces of 6000 characters; the text of system, tools and
messages, plus N for each message, the chat template's own tokens: 0 unless told) and writes the count into the record as "tokens", and into
the reply's `usage` (as the engine reports it); `--window N` refuses a request of N tokens or more as the
engine does; `--reads DIR` answers with a call of Read on the next file of DIR (sorted, one more at each
reply, across compactions) and with "ok" once the row is done; `--summary FILE` is the answer to the
client's request for a summary of the conversation (it is told by that request's own words); `--output-room`
refuses a request whose tokens and `max_tokens` together exceed the window, as Anthropic's API does;
`--cut-at N` answers a request of N tokens or more with a reply cut off at the end of the context
(stop_reason "max_tokens"), as the engine's reply ends when the context is full.

    ANTHROPIC_BASE_URL=http://127.0.0.1:8089 ANTHROPIC_API_KEY=local claude -p "Say ok." --bare
"""
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

SECRET = ("authorization", "x-api-key", "cookie", "proxy-authorization")
lock, count = Lock(), 0
ENGINE = os.environ.get("KEYHOLE_ENGINE") or Path(__file__).resolve().parent.parent / "engine/target/release/keyhole-engine.exe"  # a worktree may have none built: the main checkout's
reads = {"files": [], "next": 0}  # the row of files that --reads calls, and how far it has got
call_stop = "tool_use"  # the stop reason of a reply that is a call (--call-stop)
counted = {}  # tokens of pieces of text already counted


def parts(content):
    """The blocks of a message's content, which may also be a bare string."""
    return [{"type": "text", "text": content}] if isinstance(content, str) else content or []


def has_result(body):
    return any(p.get("type") == "tool_result" for m in body.get("messages", []) for p in parts(m.get("content")))


def text_of(body):
    """The text the model reads in a request: system, tools and every block of the messages."""
    out = [p.get("text", "") for p in parts(body.get("system"))]
    out.append(json.dumps(body.get("tools", []), ensure_ascii=False))
    for m in body.get("messages", []):
        for p in parts(m.get("content")):
            kind = p.get("type")
            if kind == "tool_use":
                out.append(p.get("name", "") + json.dumps(p.get("input"), ensure_ascii=False))
            elif kind == "tool_result":
                out.append("".join(q.get("text", "") for q in parts(p.get("content"))))
            else:
                out.append(p.get("text") or p.get("thinking") or "")
    return "\n".join(out)


def count_tokens(model, text):
    """The model's token count of `text`, in pieces of at most 6000 characters (the tokens command's limit)."""
    pieces = [text[i:i + 6000] for i in range(0, len(text), 6000)]

    def one(piece):
        key = hashlib.sha1(piece.encode()).hexdigest()
        if key not in counted:
            run = subprocess.run([str(ENGINE), "tokens", model, piece], capture_output=True, text=True, check=True)
            counted[key] = len(run.stdout.split())
        return counted[key]

    with ThreadPoolExecutor(8) as pool:
        return sum(pool.map(one, pieces))


def asks_for_summary(body):
    """Claude Code's request to summarise the conversation so far: its last message says so."""
    last = (body.get("messages") or [{}])[-1]
    return "create a detailed summary" in "".join(p.get("text", "") for p in parts(last.get("content"))).lower()


def next_read():
    """The call of Read on the next file of the row, or None when the row is done."""
    with lock:
        if reads["next"] >= len(reads["files"]):
            return None
        reads["next"] += 1
        return ("Read", json.dumps({"file_path": str(reads["files"][reads["next"] - 1])}))


def events(body, call, think=None, tokens=1, text=None, now=False, stop=None):
    """The API's stream for one reply: a call of `call` (always if `now`, else until a result is in) or the
    text `text` ("ok"), after a thinking block if `think`; `tokens` is the size of the prompt."""
    start = {"id": "msg_" + hashlib.sha1(json.dumps(body.get("messages")).encode()).hexdigest()[:16], "type": "message", "role": "assistant", "model": body.get("model", ""), "content": [],
             "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": tokens, "output_tokens": 1}}
    yield "message_start", {"type": "message_start", "message": start}
    i = 0
    if think:
        yield "content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}}
        yield "content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": think}}
        yield "content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "local"}}
        yield "content_block_stop", {"type": "content_block_stop", "index": 0}
        i = 1
    if call and (now or not has_result(body)):
        block, stop = {"type": "tool_use", "id": "toolu_local" + hashlib.sha1(call[1].encode()).hexdigest()[:8], "name": call[0], "input": {}}, call_stop
        delta = {"type": "input_json_delta", "partial_json": call[1]}
    else:
        block, stop, delta = {"type": "text", "text": ""}, stop or "end_turn", {"type": "text_delta", "text": text or "ok"}
    yield "content_block_start", {"type": "content_block_start", "index": i, "content_block": block}
    yield "content_block_delta", {"type": "content_block_delta", "index": i, "delta": delta}
    yield "content_block_stop", {"type": "content_block_stop", "index": i}
    yield "message_delta", {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None}, "usage": {"input_tokens": tokens, "output_tokens": 1}}
    yield "message_stop", {"type": "message_stop"}


def whole(body, call, think=None, tokens=1, text=None, now=False, stop=None):
    """The same reply as one message, for a request that does not stream."""
    message = None
    for name, e in events(body, call, think, tokens, text, now, stop):
        if name == "message_start":
            message = e["message"]
        elif name == "content_block_start":
            message["content"].append(dict(e["content_block"]))
        elif name == "content_block_delta" and e["delta"]["type"] == "text_delta":
            message["content"][-1]["text"] += e["delta"]["text"]
        elif name == "content_block_delta" and e["delta"]["type"] == "thinking_delta":
            message["content"][-1]["thinking"] += e["delta"]["thinking"]
        elif name == "content_block_delta" and e["delta"]["type"] == "signature_delta":
            message["content"][-1]["signature"] += e["delta"]["signature"]
        elif name == "content_block_delta":
            try:
                message["content"][-1]["input"] = json.loads(e["delta"]["partial_json"])
            except ValueError:  # a call's input cut off (`--call-stop`): as it was written
                message["content"][-1]["input"] = e["delta"]["partial_json"]
        elif name == "message_delta":
            message["stop_reason"] = e["delta"]["stop_reason"]
    return message


def handler(out, call, think=None, too_long=False, model=None, window=None, summary=None, output_room=False, per_message=0, cut_at=None):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def send(self, status, kind, data):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def answer(self):
            global count
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            try:
                body = json.loads(raw) if raw else None
            except ValueError:
                body = raw.decode("utf-8", "replace")
            with lock:
                count += 1
                n = count
            headers = {k: v for k, v in self.headers.items() if k.lower() not in SECRET}
            record = {"method": self.command, "path": self.path, "headers": headers, "body": body}
            route = self.path.split("?")[0]
            chat = self.command == "POST" and route == "/v1/messages" and isinstance(body, dict)
            tokens, note = 1, ""
            if chat and model:
                tokens = record["tokens"] = count_tokens(model, text_of(body)) + per_message * len(body.get("messages", []))
                note = f" {tokens} tokens, max_tokens {body.get('max_tokens')}"
            room = (body.get("max_tokens") or 0) if output_room and chat else 0
            refusal = None
            if chat and too_long and has_result(body):
                refusal = f"prompt is too long: {len(raw) // 4} tokens > 4095 maximum"
            elif chat and window and room and tokens + room > window:
                refusal = f"input length and `max_tokens` exceed context limit: {tokens} + {room} > {window}, decrease input length or `max_tokens` and try again"
            elif chat and window and tokens >= window:
                refusal = f"prompt is too long: {tokens} tokens > {window - 1} maximum"
            asked = chat and not refusal and summary is not None and asks_for_summary(body)
            cut = chat and not refusal and not asked and cut_at is not None and tokens >= cut_at
            nxt = next_read() if chat and not refusal and not asked and not cut and reads["files"] else None
            record["answer"] = refusal or ("summary" if asked else "cut" if cut else nxt[1] if nxt else call[1] if call and chat and not has_result(body) else "ok")
            (out / f"{n:03}.json").write_bytes(json.dumps(record, indent=1).encode())
            print(f"{n:03} {self.command} {self.path} {len(raw)} bytes{note} -> {record['answer'][:90]}", flush=True)
            if self.command == "POST" and route == "/v1/messages/count_tokens":
                size = count_tokens(model, text_of(body)) if model and isinstance(body, dict) else len(raw) // 4
                self.send(200, "application/json", json.dumps({"input_tokens": size}).encode())
            elif refusal:
                error = {"type": "error", "error": {"type": "invalid_request_error", "message": refusal}}
                self.send(400, "application/json", json.dumps(error).encode())
            elif chat:
                text = Path(summary).read_text(encoding="utf-8") if asked else "a reply the context had no room to finish" if cut else None
                stop = "max_tokens" if cut else None
                if body.get("stream"):
                    data = "".join(f"event: {name}\ndata: {json.dumps(e)}\n\n" for name, e in events(body, nxt or call, think, tokens, text, bool(nxt), stop))
                    self.send(200, "text/event-stream", data.encode())
                else:
                    self.send(200, "application/json", json.dumps(whole(body, nxt or call, think, tokens, text, bool(nxt), stop)).encode())
            else:
                error = {"type": "error", "error": {"type": "not_found_error", "message": f"no {self.command} {route} here"}}
                self.send(404, "application/json", json.dumps(error).encode())

        do_GET = do_POST = do_HEAD = do_PUT = do_DELETE = answer

    return Handler


def chars(v):
    return len(v) if isinstance(v, str) else len(json.dumps(v, ensure_ascii=False))


def show(out):
    for f in sorted(out.glob("[0-9]*.json")):
        r = json.loads(f.read_bytes())
        b = r["body"]
        if not isinstance(b, dict):
            print(f"{f.stem} {r['method']} {r['path']}")
            continue
        system = "".join(p.get("text", "") for p in parts(b.get("system")))
        tools = b.get("tools", [])
        kinds = [p.get("type") for m in b.get("messages", []) for p in parts(m.get("content"))]
        print(f"{f.stem} {r['method']} {r['path']}\n    model {b.get('model')}, max_tokens {b.get('max_tokens')}, stream {b.get('stream')}, "
              f"other fields {sorted(set(b) - {'model', 'max_tokens', 'stream', 'system', 'tools', 'messages'})}\n"
              f"    system {len(system)} characters; {len(tools)} tools, {chars(tools)} characters; "
              f"{len(b.get('messages', []))} messages, {sum(chars(m.get('content')) for m in b.get('messages', []))} characters, blocks {kinds}")


def main(argv):
    if len(argv) >= 2 and argv[0] == "show":
        return show(Path(argv[1]))
    if len(argv) < 2 or argv[0] != "record":
        sys.exit(__doc__)
    out = Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    port = int(argv[argv.index("--port") + 1]) if "--port" in argv else 8089
    call = None
    flag = lambda name: argv[argv.index(name) + 1] if name in argv else None
    global call_stop
    call_stop = flag("--call-stop") or "tool_use"
    if "--call" in argv:
        i = argv.index("--call")
        call = (argv[i + 1], argv[i + 2])
        if "--cut-call" not in argv:
            json.loads(call[1])  # a call whose arguments are not JSON would only confuse the client, unless that is the question
    think = argv[argv.index("--think") + 1] if "--think" in argv else None
    if flag("--reads"):
        reads["files"] = sorted(Path(flag("--reads")).resolve().glob("*.txt"))
    window = int(flag("--window")) if flag("--window") else None
    print(f"recording on http://127.0.0.1:{port} into {out}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), handler(out, call, think, "--too-long" in argv, flag("--tokenizer"), window, flag("--summary"), "--output-room" in argv, int(flag("--per-message") or 0), int(flag("--cut-at")) if flag("--cut-at") else None)).serve_forever()


def _checks():
    body = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    assert whole(body, None)["content"] == [{"type": "text", "text": "ok"}] and whole(body, None)["stop_reason"] == "end_turn"
    called = whole(body, ("Read", '{"file_path": "a"}'))
    assert called["stop_reason"] == "tool_use" and called["content"][0]["input"] == {"file_path": "a"}
    body["messages"].append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_local1", "content": "x"}]})
    assert whole(body, ("Read", "{}"))["stop_reason"] == "end_turn"
    assert [n for n, _ in events(body, None)] == ["message_start", "content_block_start", "content_block_delta", "content_block_stop", "message_delta", "message_stop"]
    thought = whole(body, None, "hmm")["content"]
    assert thought[0] == {"type": "thinking", "thinking": "hmm", "signature": "local"} and thought[1]["text"] == "ok"
    again = whole(body, ("Read", '{"file_path": "b"}'), now=True)  # a row of reads calls even after a result
    assert again["stop_reason"] == "tool_use" and again["content"][0]["input"] == {"file_path": "b"}
    assert whole(body, None, text="the summary", tokens=7)["content"][0]["text"] == "the summary"
    assert whole(body, None, text="part", stop="max_tokens")["stop_reason"] == "max_tokens"
    assert not asks_for_summary(body)
    body["messages"].append({"role": "user", "content": [{"type": "text", "text": "Your task is to create a detailed summary of the conversation so far."}]})
    assert asks_for_summary(body) and "x" in text_of(body) and "detailed summary" in text_of(body)


if __name__ == "__main__":
    _checks()
    main(sys.argv[1:])
