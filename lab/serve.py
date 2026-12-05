"""Talks to `engine serve` as another program would, through OpenAI's chat-completions API, and prints the transcript.

    python lab/serve.py all|tools ENGINE MODEL.gguf WARM.bin [ENGINE FLAGS...]

Starts `ENGINE serve MODEL.gguf WARM.bin --port 8091 FLAGS`, waits until it answers, runs the checks and stops it.
`tools` runs only the round trip with a tool; `all` also asks a plain question with and without streaming (once
with a chunked body, once cut by max_tokens), draws with seeds, gives a system prompt to obey, asks the round
trip's last request again and goes on with the conversation (to show the tokens kept), streams the call, asks
with tool_choice "none", sends a conversation that does not fit the context, a body that is not JSON, an unknown
path, a request as a web page would send it (an Origin; another Host) and a body too large, and leaves in the
middle of a streamed answer. Python's standard library only; the
most likely token but where seeds are drawn with, so a run repeats. Exits 1 if a check fails.
"""
import http.client
import json
import os
import socket
import subprocess
import sys
import threading
import time

PORT = 8091
WEATHER = {"type": "function", "function": {
    "name": "get_weather",
    "description": "Get the current weather in a city.",
    "parameters": {"type": "object", "properties": {
        "location": {"type": "string", "description": "The city, e.g. Paris"},
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "default": "celsius"},
    }, "required": ["location"]},
}}
failed, log = [], []  # the checks that failed; the server's output


def check(ok, what):
    print(f"  {'ok' if ok else 'FAILED'}: {what}")
    if not ok:
        failed.append(what)


def send(method, path, body=None, chunked=False, **more):
    """(status, decoded JSON or text) of one request; `more` are headers beside or in place of the usual ones."""
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=300)
    data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
    headers = {"Content-Type": "application/json", **more}
    if chunked:  # in two chunks, the way a client that streams its upload sends it
        conn.request(method, path, body=iter([data[:20], data[20:]]), headers=headers, encode_chunked=True)
    else:
        conn.request(method, path, body=data, headers=headers)
    r = conn.getresponse()
    text = r.read().decode()
    conn.close()
    try:
        return r.status, json.loads(text)
    except ValueError:
        return r.status, text


def chat(messages, **options):
    """The answer's message, finish_reason and usage; streamed when options say so, joined from the deltas."""
    body = dict(dict(messages=messages, temperature=0), **options)
    if not options.get("stream"):
        status, reply = send("POST", "/v1/chat/completions", body)
        assert status == 200, (status, reply)
        return reply["choices"][0]["message"], reply["choices"][0]["finish_reason"], reply["usage"]
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=300)
    conn.request("POST", "/v1/chat/completions", body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    r = conn.getresponse()
    assert r.status == 200 and r.getheader("Content-Type") == "text/event-stream", r.status
    message, finish, usage, events = {"role": "assistant", "content": "", "reasoning_content": ""}, None, None, 0
    for line in r:
        line = line.decode().strip()
        if not line.startswith("data: "):
            continue
        if line == "data: [DONE]":
            break
        events += 1
        chunk = json.loads(line[6:])
        choice = chunk["choices"][0]
        delta, finish, usage = choice["delta"], choice["finish_reason"] or finish, chunk.get("usage", usage)
        for key in ("content", "reasoning_content"):
            message[key] += delta.get(key) or ""
        for call in delta.get("tool_calls", []):
            calls = message.setdefault("tool_calls", [])
            if call["index"] == len(calls):
                calls.append({"id": call["id"], "type": "function", "function": {"name": call["function"]["name"], "arguments": ""}})
            calls[call["index"]]["function"]["arguments"] += call["function"].get("arguments", "")
    conn.close()
    message["events"] = events
    return message, finish, usage


def show(what, message, finish, usage):
    reasoning = (message.get("reasoning_content") or "").replace("\n", " ")
    print(f"== {what}")
    print(f"  reasoning: {reasoning[:150]}{' ...' if len(reasoning) > 150 else ''}")
    if message.get("content"):
        print("  answer: " + message["content"].replace("\n", "\n          "))
    for call in message.get("tool_calls", []):
        print(f"  call: {call['function']['name']}({call['function']['arguments']}) id {call['id']}")
    print(f"  finish_reason {finish}; {usage['prompt_tokens']} prompt tokens, {usage['prompt_tokens_details']['cached_tokens']} of them kept; {usage['completion_tokens']} written"
          + (f"; {message['events']} events" if "events" in message else ""))


def tools():
    """A tool declared, a question that needs it, the call, its result, the answer that uses it."""
    messages = [{"role": "user", "content": "What is the weather like in Paris right now?"}]
    message, finish, first = chat(messages, tools=[WEATHER])
    show("a question that needs the tool", message, finish, first)
    calls = message.get("tool_calls", [])
    check(finish == "tool_calls" and len(calls) == 1 and calls[0]["function"]["name"] == "get_weather", "the model calls get_weather")
    arguments = json.loads(calls[0]["function"]["arguments"]) if calls else {}
    check("Paris" in arguments.get("location", ""), f"its arguments are JSON and name Paris: {arguments}")
    # The client sends the conversation back whole, the assistant's message as it came, and the tool's result.
    messages += [message, {"role": "tool", "tool_call_id": calls[0]["id"] if calls else "", "content": json.dumps({"temperature_c": 18, "conditions": "light rain"})}]
    message, finish, usage = chat(messages, tools=[WEATHER])
    show("the tool's result sent back", message, finish, usage)
    check(finish == "stop" and "18" in message["content"] and "rain" in message["content"].lower(), "the answer uses the result: 18 degrees and rain")
    check(usage["prompt_tokens_details"]["cached_tokens"] >= first["prompt_tokens"], "the conversation up to the call was not run again")
    return messages, message, first


def everything():
    question = [{"role": "user", "content": "What is the capital of France? Answer in one word."}]
    plain = chat(question)
    show("a plain question, not streamed", *plain)
    check(plain[1] == "stop" and "Paris" in plain[0]["content"], "the answer is Paris")
    check(plain[0]["reasoning_content"] and plain[0]["reasoning_content"] not in plain[0]["content"], "the reasoning is in reasoning_content, not in content")
    streamed = chat(question, stream=True)
    show("the same question, streamed", *streamed)
    check(streamed[0]["content"] == plain[0]["content"] and streamed[0]["reasoning_content"] == plain[0]["reasoning_content"], "the streamed answer and reasoning are the ones not streamed")
    check(streamed[2]["prompt_tokens_details"]["cached_tokens"] == streamed[2]["prompt_tokens"] - 1, "all of the prompt but its last token was kept")
    status, reply = send("POST", "/v1/chat/completions", dict(messages=question, temperature=0), chunked=True)
    print(f"== the same question, its body sent in chunks: HTTP {status}, answer {reply['choices'][0]['message']['content']!r}")
    check(status == 200 and reply["choices"][0]["message"]["content"] == plain[0]["content"], "a chunked body is read")

    message, finish, usage = chat(question, max_tokens=5)
    show("the same question with max_tokens 5", message, finish, usage)
    check(finish == "length" and usage["completion_tokens"] == 5, "cut at 5 tokens, finish_reason length")
    joke = [{"role": "user", "content": "Tell me a one-line joke."}]
    draws = [chat(joke, temperature=1.0, top_p=0.9, seed=seed, reasoning_effort="low")[0] for seed in (7, 7, 8)]
    print("== a joke drawn at temperature 1, top_p 0.9, with the seeds 7, 7 and 8:" + "".join(f"\n  {d['reasoning_content']!r} {d['content']!r}" for d in draws))
    draws = [(d["reasoning_content"], d["content"]) for d in draws]
    check(draws[0] == draws[1] and draws[0] != draws[2], "one seed gives one reply, another seed another")

    system = [{"role": "system", "content": "Always answer in French, in one short sentence."}, {"role": "user", "content": "What is the capital of Italy?"}]
    message, finish, usage = chat(system)
    show("a system prompt to obey: answer in French", message, finish, usage)
    words = message["content"].lower()
    check("rome" in words and any(w in words for w in (" est ", "la capitale", "c'est")), "the answer is French")

    messages, answer, first = tools()
    message, finish, usage = chat(messages, tools=[WEATHER])
    show("the round trip's last request, again", message, finish, usage)
    check(message["content"] == answer["content"], "the same answer")
    check(usage["prompt_tokens_details"]["cached_tokens"] == usage["prompt_tokens"] - 1, "all of the prompt but its last token was kept")
    # Once an answer follows the call, the template no longer shows the call's reasoning: the history
    # changes there, and what follows it is run again.
    message, finish, usage = chat(messages + [answer, {"role": "user", "content": "And what is that in Fahrenheit?"}], tools=[WEATHER])
    show("the conversation goes on", message, finish, usage)
    check(usage["prompt_tokens_details"]["cached_tokens"] >= first["prompt_tokens"], "everything before the model's first reply was kept")
    streamed = chat(messages[:1], tools=[WEATHER], stream=True)
    show("the question that needs the tool, streamed", *streamed)
    check([(c["function"]["name"], c["function"]["arguments"]) for c in streamed[0].get("tool_calls", [])] == [(c["function"]["name"], c["function"]["arguments"]) for c in messages[1]["tool_calls"]]
          and streamed[1] == "tool_calls", "the streamed call is the one not streamed")
    message, finish, usage = chat(messages[:1], tools=[WEATHER], tool_choice="none")
    show("the same question with tool_choice none: no tools are declared", message, finish, usage)
    check(finish == "stop" and not message.get("tool_calls") and message["content"], "no call, an answer")

    status, reply = send("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hello " * 5000}]})
    print(f"== a conversation that does not fit: HTTP {status}: {reply}")
    check(status == 400 and reply["error"]["code"] == "context_length_exceeded", "refused as context_length_exceeded")
    status, reply = send("POST", "/v1/chat/completions", b"{this is not JSON")
    print(f"== a body that is not JSON: HTTP {status}: {reply}")
    check(status == 400 and reply["error"]["type"] == "invalid_request_error", "refused as invalid_request_error")
    status, reply = send("GET", "/v1/nothing")
    print(f"== an unknown path: HTTP {status}: {reply}")
    check(status == 404 and "error" in reply, "not found")
    # A web page must not reach the server. A browser sends such a POST to another site without asking first
    # (text/plain is a "simple request") and names the page in Origin; under a name made to point at this PC
    # (DNS rebinding) the page is the same site to the browser, and Host is that name.
    ask = {"messages": [{"role": "user", "content": "Say yes."}], "max_tokens": 4}
    for what, more in (("a web page's request (it names an Origin)", {"Origin": "http://evil.example", "Content-Type": "text/plain"}),
                       ("a request under a name that is not this PC's (Host)", {"Host": f"evil.example:{PORT}"})):
        status, reply = send("POST", "/v1/chat/completions", ask, **more)
        print(f"== {what}: HTTP {status}: {reply}")
        check(status == 403 and reply["error"]["type"] == "permission_error", "refused as permission_error")
    status, reply = send("POST", "/v1/chat/completions", ask, Host=f"localhost:{PORT}")
    print(f"== the same request as localhost: HTTP {status}")
    check(status == 200, "answered")
    s = socket.create_connection(("127.0.0.1", PORT))
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: 100000000\r\n\r\n{")
    answer = s.recv(4096).decode()
    s.close()
    print(f"== a body of 100 MB announced: {answer.splitlines()[0]}: {answer.split(chr(10))[-1]}")
    check(answer.startswith("HTTP/1.1 413"), "refused before it is read")

    # A client that goes away in the middle of a streamed answer.
    body = json.dumps({"messages": [{"role": "user", "content": "Count from 1 to 300, one number per line."}], "stream": True, "temperature": 0, "max_tokens": 1000}).encode()
    s = socket.create_connection(("127.0.0.1", PORT))
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
    got = b""
    while got.count(b"data: ") < 10 and (part := s.recv(4096)):
        got += part
    s.close()
    print(f"== a client that leaves after {got.count(b'data: ')} events of a streamed answer")
    t0 = time.time()
    message, finish, usage = chat(question)
    print(f"  the next request is answered {time.time() - t0:.1f} s later: {message['content']!r}")
    check(message["content"] == plain[0]["content"], "the server goes on")
    left = [line for line in log if "went away" in line]
    written = int(left[0].split(" written in ")[0].rsplit(" ", 1)[1]) if left else None
    check(written is not None and written < 100, f"it stopped writing for the client that left, after {written} tokens")


def main(part, engine, model, warm, *flags):
    sys.stdout.reconfigure(encoding="utf-8")
    engine = os.path.abspath(engine)  # Windows does not find a program by a relative path with slashes
    proc = subprocess.Popen([engine, "serve", model, warm, "--port", str(PORT), *flags], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
    threading.Thread(target=lambda: log.extend(proc.stdout), daemon=True).start()
    try:
        t0 = time.time()
        while True:
            assert proc.poll() is None and time.time() - t0 < 120, "the server did not come up:\n" + "".join(log)
            try:
                status, models = send("GET", "/v1/models")
                break
            except OSError:
                time.sleep(0.5)
        print(f"== GET /v1/models after {time.time() - t0:.1f} s: HTTP {status}: {models}")
        own = models["data"][0].get("keyhole", {})
        check(isinstance(own.get("context"), int) and own["context"] > 0 and own.get("pictures") is False, "it says its context, and that this model sees no pictures")
        tools() if part == "tools" else everything()
    finally:
        proc.terminate()
        proc.wait()
        time.sleep(0.2)
        print("== the server's log\n" + "".join(log).rstrip())
    print(f"{'all checks passed' if not failed else f'{len(failed)} checks failed'}; the server is stopped")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main(*sys.argv[1:])
