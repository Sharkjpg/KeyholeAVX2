"""llama.cpp's llama-server on a few chat requests, with or without a speculative draft: one rig job.

    python -I lab/qwen4_mtp_llama.py SERVER OUT WHICH N_PREDICT SERVER_FLAGS...

Starts SERVER (llama-server.exe) with SERVER_FLAGS (they name the model, and the draft if any)
and -lv 5, so that every draft llama.cpp makes is in its log with its three best candidates.
WHICH is a comma list of the requests below (prose, code, tool). Each is rendered by the
model's own chat template with thinking off (on with THINK=1 in the environment), cut into tokens by the server, and completed from
those tokens at temperature 0 (greedy), N_PREDICT tokens at most. Writes OUT.json (per request:
prompt tokens, reply tokens, text, llama.cpp's timings) and OUT.log (the server's log), then
stops the server.

`drafts` reads the drafts back out of OUT.log and lines them up with the replies:

    python -I lab/qwen4_mtp_llama.py drafts OUT
"""
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

PORT = 8097
TOOLS = [
    {"type": "function", "function": {"name": "read_file", "description": "Read a text file of the repository.",
                                      "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "Path from the repository root."}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "run_command", "description": "Run a shell command in the repository and return its output.",
                                      "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
]
REQUESTS = {
    "prose": {"messages": [{"role": "user", "content": "Write one paragraph, about 150 words, on why lighthouses were built where they were."}]},
    "code": {"messages": [{"role": "user", "content": "Write a Python function merge_intervals(intervals) that merges overlapping intervals and returns them sorted, with a docstring and a short test. Only the code."}]},
    "tool": {"messages": [{"role": "user", "content": "What does the main function in src/main.rs do? Look at the file first."}], "tools": TOOLS},
}


def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def ready():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as r:
            return r.status == 200
    except (urllib.error.URLError, ConnectionError, TimeoutError):
        return False


def run(server, out, which, n_predict, *flags):
    log = open(out + ".log", "w")
    t0 = time.time()
    proc = subprocess.Popen([server, *flags, "--port", str(PORT), "-np", "1", "--jinja", "-lv", "5"], stdout=log, stderr=subprocess.STDOUT)
    try:
        while not ready():
            assert proc.poll() is None, f"the server stopped: see {out}.log"
            time.sleep(0.5)
        print(f"server ready after {time.time() - t0:.1f} s", flush=True)
        results = {"flags": list(flags), "load_s": time.time() - t0, "requests": {}}
        for name in which.split(","):
            body = {**REQUESTS[name], "chat_template_kwargs": {"enable_thinking": os.environ.get("THINK") == "1"}}
            text = post("/apply-template", body)["prompt"]
            prompt = post("/tokenize", {"content": text})["tokens"]
            r = post("/completion", {"prompt": prompt, "n_predict": int(n_predict), "temperature": 0, "return_tokens": True, "cache_prompt": False})
            results["requests"][name] = {"prompt": prompt, "reply": r["tokens"], "text": r["content"], "timings": r["timings"]}
            t = r["timings"]
            print(f"{name}: {len(prompt)} prompt tokens in {t['prompt_ms'] / 1e3:.1f} s, {t['predicted_n']} written at {t['predicted_per_second']:.2f} tok/s"
                  + (f", drafted {t['draft_n']}, accepted {t['draft_n_accepted']}" if "draft_n" in t else ""), flush=True)
            json.dump(results, open(out + ".json", "w"), indent=1)
    finally:
        proc.terminate()
        proc.wait(30)
        log.close()


CAND = re.compile(r"draft candidate +(\d+), pos +(\d+): +(\d+) \( *([0-9.]+)\)")


def drafts(out):
    """The drafts of OUT.log, one list per draft call: [[(id, p) of the 3 candidates] per step],
    matched to the requests of OUT.json in order. For each request it prints the rounds (start
    position, drafts, how many the replies accepted) and the counts llama.cpp reported, and writes
    OUT-drafts.json: per request, a list of [pos0, [[id, p], ...] per step]."""
    per_request = []  # draft calls, split where the server starts a request
    for line in open(out + ".log", encoding="utf-8", errors="replace"):
        if "launch_slot_" in line and "processing task" in line:
            per_request.append([])
        cut = re.search(r"truncating draft to (\d+) tokens", line)
        if cut:  # the server keeps only what still fits in the reply
            assert per_request and per_request[-1], "a cut with no draft logged before it: not the MTP driver's log"
            del per_request[-1][-1][int(cut[1]):]
        m = CAND.search(line)
        if not m:
            continue
        k, step, tok, p = int(m[1]), int(m[2]), int(m[3]), float(m[4])
        calls = per_request[-1]
        if k == 0 and step == 0:
            calls.append([])
        if k == 0:
            calls[-1].append([])
        calls[-1][-1].append([tok, p])
    res = json.load(open(out + ".json"))["requests"]
    assert len(per_request) == len(res), f"{len(per_request)} requests in the log, {len(res)} in the results"
    found = {}
    for (name, r), calls in zip(res.items(), per_request):
        seq = r["prompt"] + r["reply"]
        pos0, end, rounds, acc = len(r["prompt"]), len(seq) - 1, [], []
        last = end - (seq[-1] in (248044, 248046))  # llama.cpp stops accepting at the end of the reply: that token is the target's own
        for call in calls:  # one round per draft call
            d = [step[0][0] for step in call]
            a = 0
            while a < len(d) and pos0 + 1 + a <= last and d[a] == seq[pos0 + 1 + a]:
                a += 1
            rounds.append([pos0, call])
            acc.append(a)
            pos0 += a + 1
        assert pos0 <= end + 1, f"{name}: the drafts do not line up with the reply"
        found[name] = rounds
        t = r["timings"]
        print(f"{name}: {len(rounds)} rounds, accepted {sum(acc)} of {sum(len(c) for _, c in rounds)} drafted"
              f" (llama.cpp: {t.get('draft_n_accepted')} of {t.get('draft_n')}); tokens per pass {(sum(acc) + len(acc)) / max(len(acc), 1):.3f}")
    json.dump(found, open(out + "-drafts.json", "w"))


if __name__ == "__main__":
    if sys.argv[1] == "drafts":
        drafts(sys.argv[2])
    else:
        run(*sys.argv[1:])
