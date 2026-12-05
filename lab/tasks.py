"""A yardstick of task accuracy for gpt-oss and Qwen3.8: questions whose answers are known by construction.

Perplexity does not measure these chat models (results/archive/reference.md), and the KL from exact
gpt-oss-120b is a distance, not a quality (results/archive/prebuild.md). This asks questions that a
seeded program writes and checks, so two models (or one model with a trick) can be compared
on the share of the same questions each one solves.

    python lab/tasks.py make SEED N OUT.json [FAMILY:LEVEL ...]    # N tasks per family and level (default: TEST, the yardstick)
    python -I lab/tasks.py vocab A.gguf B.gguf OUT.json             # the vocabulary, once both models are seen to share it (reads the model files)
    python lab/tasks.py tokenize SERVER.exe MODEL.gguf TASKS.json DATE OUT.bin   # gpt-oss: the prompts in the chat format, for `engine answer` (starts llama-server)
    python -I lab/tasks.py tokenize-qwen SERVER.exe MODEL.gguf TEMPLATE.gguf TASKS.json EFFORT OUT.bin   # the same in TEMPLATE's chat format
    python -I lab/tasks.py llama MODEL.gguf SERVER.exe PROMPTS.bin OUT.bin --tokens N [--seconds S]     # `engine answer` on llama.cpp, all on the GPU
    python -I lab/tasks.py chat-requests TASKS.json IDS OUT.json EFFORT=PROMPTS.bin ...   # the requests chat sends, and llama.cpp's prompts for them (engine servecheck)
    python -I lab/tasks.py chat ENGINE.exe TASKS.json IDS EFFORTS OUT.jsonl SECONDS MODEL WARM [SERVER FLAGS]   # one rig job through `engine serve` (lab/serve-tasks.sh)
    python -I lab/tasks.py chat-score TASKS.json OUT.jsonl [CONTROL.jsonl]                # its verdicts, tokens and seconds, beside the control's `table`
    python -I lab/tasks.py chat-same TASKS.json A.jsonl B.jsonl                           # per request: the same final answer as run A, the same reply
    python lab/tasks.py rest PROMPTS.bin REST.bin OUT.bin [OUT.bin ...]          # the prompts a stopped `engine answer` has not reached
    python lab/tasks.py score TASKS.json VOCAB.json LIMIT NAME[@TOKENS]=OUT.bin[,OUT.bin...] [NAME=...]   # LIMIT: the --tokens the engine was given; TOKENS: a lower one for that run
    python lab/tasks.py show TASKS.json VOCAB.json LIMIT OUT.bin[,OUT.bin...] [FAMILY] [CATEGORY]
    python lab/tasks.py table TASKS.json VOCAB.json LIMIT OUT.bin[,OUT.bin...] OUT.jsonl     # per task: reply, tokens, verdict, where the answer first stands
    python lab/tasks.py power [N ...]                               # what N tasks can show (default: 70 and 175)
    python lab/tasks.py check                                       # self-check

The engine's files hold token sequences: u32 count, then per sequence u32 length and its tokens.
"""
import datetime
import http.client
import itertools
import json
import math
import os
import random
import re
import statistics
import struct
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # run with -I, which leaves the script's own directory out
from chat import post  # noqa: E402

NAMES = "Ana Ben Cleo Dev Eli Fay Gus Hana Ivo Jun Kai Lea Max Nia Omar Pia Raj Sol Tess Uma Vic Wes Xena Yuri Zoe Abe Bea Cal Dora Finn".split()
COLORS = "red blue green yellow white black purple orange pink brown".split()
ITEMS = "apples marbles stickers coins cards stamps pencils shells beads books".split()
LETTERS = "abcdefghijklmnopqrstuvwxyz"
ORDINAL = "first second third fourth fifth sixth seventh eighth ninth tenth eleventh".split()
ELEMENTS = """hydrogen helium lithium beryllium boron carbon nitrogen oxygen fluorine neon sodium magnesium
aluminum silicon phosphorus sulfur chlorine argon potassium calcium scandium titanium vanadium chromium
manganese iron cobalt nickel copper zinc gallium germanium arsenic selenium bromine krypton rubidium strontium
yttrium zirconium niobium molybdenum technetium ruthenium rhodium palladium silver cadmium indium tin antimony
tellurium iodine xenon cesium barium lanthanum cerium praseodymium neodymium promethium samarium europium
gadolinium terbium dysprosium holmium erbium thulium ytterbium lutetium hafnium tantalum tungsten rhenium osmium
iridium platinum gold mercury thallium lead bismuth polonium astatine radon francium radium actinium thorium
protactinium uranium neptunium plutonium americium curium berkelium californium einsteinium fermium mendelevium
nobelium lawrencium rutherfordium dubnium seaborgium bohrium hassium meitnerium darmstadtium roentgenium
copernicium nihonium flerovium moscovium livermorium tennessine oganesson""".split()  # in order of atomic number
FINAL = "<|channel|>final<|message|>"  # gpt-oss's answer follows this
THINK_END = "</think>"  # Qwen's follows its reasoning's end


def task(question, form, answer, kind="int", choices=None):
    t = {"question": f'{question}\nReply with "Answer: " followed by {form}.', "answer": answer, "kind": kind}
    return t | ({"choices": choices} if choices else {})


# Each family: (random generator, level 1 to 10) -> a task. Higher levels are harder.


def mul(rng, level):
    da, db = [(2, 2), (3, 2), (3, 3), (4, 3), (4, 4), (5, 4), (5, 5), (6, 5), (6, 6), (7, 7)][level - 1]
    a, b = rng.randrange(10 ** (da - 1), 10**da), rng.randrange(10 ** (db - 1), 10**db)
    return task(f"What is {a} × {b}?", "the number", a * b)


def add(rng, level):
    d = [4, 6, 8, 10, 13, 16, 20, 25, 30, 40][level - 1]
    xs = [rng.randrange(10 ** (d - 1), 10**d) for _ in range(3)]
    return task(f"What is {' + '.join(map(str, xs))}?", "the number", sum(xs))


def word(rng, level):
    """A story of level + 1 steps, each changing how many things someone has."""
    who, it = rng.choice(NAMES), rng.choice(ITEMS)
    n = rng.randint(20, 80)
    text = [f"{who} has {n} {it}."]
    for _ in range(level + 1):
        op = rng.choice(["buy", "give", "packs", "double", "share", "sell"])
        boxes = [k for k in range(2, 7) if n % k == 0]
        if op == "buy" or (op == "share" and not boxes) or (op in ("give", "sell") and n < 12) or (op == "double" and n > 300):
            k = rng.randint(5, 40)
            n, line = n + k, f"Then {who} buys {k} more."
        elif op == "give":
            k = rng.randint(2, n // 2)
            n, line = n - k, f"{who} gives {k} to a friend."
        elif op == "packs":
            p, m = rng.randint(2, 6), rng.randint(3, 12)
            n, line = n + p * m, f"{who} buys {p} packs of {m} {it}."
        elif op == "double":
            n, line = 2 * n, f"{who} doubles the number of {it}."
        elif op == "share":
            k = rng.choice(boxes)
            n, line = n // k, f"{who} splits the {it} equally into {k} boxes, keeps one box and gives the others away."
        else:
            d = rng.randint(2, 5)
            k = rng.randint(2, min(9, (n - 1) // d))
            n, line = n - d * k, f"{who} sells {k} {it} a day for {d} days."
        text.append(line)
    assert n > 0
    return task(f"{' '.join(text)} How many {it} does {who} have now?", "the number", n)


def sort(rng, level):
    nums = rng.sample(range(1, 1000), [5, 8, 10, 12, 14, 16, 18, 20, 25, 30][level - 1])
    return task(f"Sort these numbers from smallest to largest: {', '.join(map(str, nums))}.", "the sorted numbers, separated by commas", sorted(nums), "list")


def count(rng, level):
    length = [8, 12, 16, 24, 32, 40, 48, 64, 80, 100][level - 1]
    ch = rng.choice(LETTERS)
    k = rng.randint(2, length // 3)
    s = [ch] * k + [rng.choice(LETTERS.replace(ch, "")) for _ in range(length - k)]
    rng.shuffle(s)
    return task(f'How many times does the letter "{ch}" appear in "{"".join(s)}"?', "the number", k)


def dates(rng, level):
    spans = [(10, 40), (40, 150), (150, 500), (500, 2000), (2000, 8000), (8000, 30000), (30000, 100000), (100000, 300000), (300000, 1000000), (1000000, 2500000)]
    lo, hi = spans[level - 1]
    start = datetime.date(1950, 1, 1) + datetime.timedelta(rng.randrange(36500))
    n = rng.randint(lo, hi)
    return task(f"What is the date {n} days after {start}?", "the date as YYYY-MM-DD", str(start + datetime.timedelta(n)), "date")


def reverse(rng, level):
    s = "".join(rng.choice(LETTERS) for _ in range([5, 7, 9, 12, 15, 20, 25, 30, 40, 50][level - 1]))
    return task(f'Reverse the string "{s}".', "the reversed string", s[::-1], "str")


def lies(rng, level):
    """Who tells the truth, down a chain of people who each say whether the one before lies."""
    people = rng.sample(NAMES, [3, 5, 7, 9, 12, 15, 18, 21, 25, 30][level - 1])
    honest = rng.random() < 0.5
    text = ["Each person either always tells the truth or always lies.", f"{people[0]} {'tells the truth' if honest else 'lies'}."]
    for a, b in zip(people, people[1:]):
        claim = rng.random() < 0.5  # b says that a tells the truth
        text.append(f"{b} says {a} {'tells the truth' if claim else 'lies'}.")
        honest = claim == honest
    return task(f"{' '.join(text)} Does {people[-1]} tell the truth?", "Yes or No", "Yes" if honest else "No", "choice", ["Yes", "No"])


def order(rng, level):
    """Who is k-th oldest, from shuffled comparisons of neighbours in age."""
    people = rng.sample(NAMES, level + 2)  # oldest first
    clues = [f"{a} is older than {b}." if rng.random() < 0.5 else f"{b} is younger than {a}." for a, b in zip(people, people[1:])]
    rng.shuffle(clues)
    k = rng.randrange(1, len(people) - 1)
    return task(f"Each of them has a different age. {' '.join(clues)} Who is the {ORDINAL[k]} oldest?", "the name", people[k], "choice", people)


def shuffle(rng, level):
    """Which ball someone holds after a series of swaps."""
    n, swaps = [(3, 3), (3, 5), (4, 6), (5, 8), (5, 11), (6, 14), (7, 18), (8, 24), (9, 30), (10, 36)][level - 1]
    people, colors = rng.sample(NAMES, n), rng.sample(COLORS, n)
    has = dict(zip(people, colors))
    text = [", ".join(f"{p} has a {c} ball" for p, c in has.items()) + ". Then, in turn:"]
    for _ in range(swaps):
        a, b = rng.sample(people, 2)
        has[a], has[b] = has[b], has[a]
        text.append(f"{a} and {b} swap balls.")
    who = rng.choice(people)
    return task(f"{' '.join(text)} What color is {who}'s ball now?", "the color", has[who], "choice", colors)


STATEMENTS = ["a = a + b", "b = b + i", "a = a - i", "b = b * 2 % 17", "a = a * 3 % 20", "c = c + a", "c = c + i * b", "a, b = b, a",
              "if a > b:\n        a = a - b\n    else:\n        b = b - a + 1", "if i % 2 == 0:\n        c = c - b"]


def program(rng, level):
    loops, size = [(2, 1), (3, 2), (4, 2), (4, 3), (5, 3), (6, 4), (8, 4), (10, 5), (12, 6), (15, 7)][level - 1]
    body = "\n".join("    " + s for s in rng.sample(STATEMENTS, size))
    code = f"a = {rng.randint(1, 9)}\nb = {rng.randint(1, 9)}\nc = 0\nfor i in range({loops}):\n{body}\nprint(a + b + c)"
    out = []
    exec(code, {"print": out.append})  # our own generated code
    return task(f"What does this Python program print?\n\n{code}", "the number", out[0])


def elements(rng, level):
    zs = rng.sample(range(1, 119), level)
    names = [ELEMENTS[z - 1] for z in zs]
    if level == 1:
        return task(f"What is the atomic number of {names[0]}?", "the number", zs[0])
    return task(f"What is the sum of the atomic numbers of {', '.join(names[:-1])} and {names[-1]}?", "the number", sum(zs))


FAMILIES = {f.__name__: f for f in (mul, add, word, sort, count, dates, reverse, lies, order, shuffle, program, elements)}
# The yardstick. Chosen on gpt-oss-20b alone (seed "dev"): per family, the hardest level at which its
# mean reply was at most 300 tokens and it solved some but not all of the development tasks.
# lies, order, shuffle, program and elements had no such level: gpt-oss-20b solves them unless
# the reply runs past 300 tokens.
TEST = "mul:9 add:5 word:9 sort:9 count:9 dates:3 reverse:3".split()


def make(seed, n, out_path, *specs):
    """Task i of every spec, then task i + 1 of every spec, ...: any first k * len(specs) tasks are balanced."""
    tasks = []
    for i in range(int(n)):
        for spec in specs or TEST:
            family, level = spec.split(":")
            rng = random.Random(f"{seed}/{family}/{level}/{i}")  # a task does not depend on which others are made
            tasks.append({"family": family, "level": int(level)} | FAMILIES[family](rng, int(level)))
    Path(out_path).write_text(json.dumps(tasks, indent=1))
    print(f"{len(tasks)} tasks -> {out_path}")


def vocab(a_path, b_path, out_path):
    """The vocabulary both models share, and the marker their answer follows ("final"; FINAL when absent)."""
    from gguf_bytes import header

    keys = ("tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.pre", "tokenizer.ggml.eos_token_id")
    a, b = header(a_path, keys)[0], header(b_path, keys)[0]
    for key in keys:
        assert a[key] == b[key], f"the two models differ in {key}"
    tokens, eos = a["tokenizer.ggml.tokens"], a["tokenizer.ggml.eos_token_id"]
    final = THINK_END if THINK_END in tokens else FINAL
    Path(out_path).write_text(json.dumps({"tokens": tokens, "eos": eos, "final": final}))
    # Qwen3.8-27B's file carries another template than Flash-Next's: both are then prompted with one (tokenize-qwen).
    template = "the same chat template" if a.get("tokenizer.chat_template") == b.get("tokenizer.chat_template") else "not the same chat template"
    print(f"both models: the same {len(tokens)} tokens, merges and pre-tokenizer, {template}; a reply ends at {eos} {tokens[eos]}, its answer follows {final}")


def write_seqs(path, seqs):
    with open(path, "wb") as f:
        f.write(struct.pack("<I", len(seqs)))
        for s in seqs:
            f.write(struct.pack(f"<{1 + len(s)}I", len(s), *s))


def read_seqs(path):
    """The sequences of such a file. A stopped run leaves fewer than its count: those it has are returned."""
    b = Path(path).read_bytes()
    w = struct.unpack(f"<{len(b) // 4}I", b[: len(b) // 4 * 4])
    seqs, at = [], 1
    while w and len(seqs) < w[0] and at < len(w) and at + 1 + w[at] <= len(w):
        seqs.append(list(w[at + 1 : at + 1 + w[at]]))
        at += 1 + w[at]
    return seqs


def tokenize(server, model, tasks_path, date, out_path, port="8097"):
    """Each question as the user's message in the model's chat format, reasoning effort low, the
    date in the system message fixed to DATE so that the prompts do not change from day to day."""
    tasks = json.loads(Path(tasks_path).read_text())
    url = f"http://127.0.0.1:{port}"
    log = open(out_path + ".server.log", "w")
    # As little as possible loaded: no GPU, no warm-up, a small context. Only the template and the tokenizer are used.
    cmd = [server, "-m", model, "-ngl", "0", "-dev", "none", "--no-warmup", "-c", "512", "-np", "1", "-t", "1", "--port", port, "--reasoning-effort", "low"]
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    t0, seqs = time.time(), []
    try:
        while True:
            assert proc.poll() is None and time.time() - t0 < 120, f"llama-server did not come up; see {log.name}"
            try:
                urllib.request.urlopen(url + "/health", timeout=5)
                break
            except OSError:
                time.sleep(0.5)
        for t in tasks:
            text = post(url + "/apply-template", {"messages": [{"role": "user", "content": t["question"]}]})["prompt"]
            text, dated = re.subn(r"Current date: \d{4}-\d{2}-\d{2}", f"Current date: {date}", text)
            assert dated == 1 and "Reasoning: low" in text, text
            seqs.append(post(url + "/tokenize", {"content": text, "parse_special": True})["tokens"])
    finally:
        proc.terminate()
        proc.wait()
    write_seqs(out_path, seqs)
    lengths = [len(s) for s in seqs]
    print(f"server up in {time.time() - t0:.1f} s in all, now stopped (exit {proc.returncode})")
    print(f"{len(seqs)} prompts -> {out_path}: {sum(lengths)} tokens, {min(lengths)} to {max(lengths)} each, mean {sum(lengths) / len(seqs):.1f}")
    print(f"the last prompt, as text:\n{text}")


def tokenize_qwen(server, model, template, tasks_path, effort, out_path, port="8097"):
    """Each question as the user's message, alone, in the chat format of TEMPLATE.gguf (Flash-Next's: MODEL is
    Qwen3.8-27B, which shares its vocabulary and which llama.cpp can open), with thinking on at EFFORT (xhigh,
    medium or low: the line the template puts in the system message). The template has no date."""
    from qwenfixture import start

    tasks = json.loads(Path(tasks_path).read_text())
    url = f"http://127.0.0.1:{port}"
    proc, tmpl = start(server, model, template, port, False, out_path + ".server.log")
    t0, seqs = time.time(), []
    try:
        for t in tasks:
            text = post(url + "/apply-template", {"messages": [{"role": "user", "content": t["question"]}], "reasoning_effort": effort})["prompt"]
            # xhigh and low have a line in the system message; medium has none; none closes the reasoning in the prompt
            opened = "<think>\n\n</think>\n\n" if effort == "none" else "<think>\n"
            assert text.endswith("<|im_start|>assistant\n" + opened) and (f"Reasoning effort is set to {effort}." in text) == (effort in ("xhigh", "low")), text
            seqs.append(post(url + "/tokenize", {"content": text, "parse_special": True})["tokens"])
    finally:
        proc.terminate()
        proc.wait()
    write_seqs(out_path, seqs)
    lengths = [len(s) for s in seqs]
    print(f"rendered and cut into tokens in {time.time() - t0:.1f} s, server stopped; the template it was given: {tmpl}")
    print(f"{len(seqs)} prompts -> {out_path}: {sum(lengths)} tokens, {min(lengths)} to {max(lengths)} each, mean {sum(lengths) / len(seqs):.1f}")
    print(f"the last prompt, as text:\n{text}")


def llama(model, server, prompts_path, out_path, *flags, port="8098"):
    """`engine answer` on llama.cpp: MODEL with every layer on the GPU, each prompt from an empty cache, the most
    likely token each time, up to --tokens; the same files out, the end token left out as the engine leaves it,
    and the same rule for --seconds: no prompt is started that might not end in time (lab/answer.sh gives the
    server as WARM). The prompts are tokens already, so the server's chat template is not used. A reply still
    running at --seconds is given up, unsaved, and the server stopped: a rig job's limit must not leave it running."""
    t_start, opts = time.time(), dict(zip(flags[::2], flags[1::2]))
    limit, seconds = int(opts["--tokens"]), float(opts.get("--seconds", "inf"))
    prompts = read_seqs(prompts_path)
    url = f"http://127.0.0.1:{port}"
    cmd = [server, "-m", model, "-ngl", "99", "-c", "8192", "-fa", "on", "--no-warmup", "-np", "1", "-t", "8", "--port", port]
    proc = subprocess.Popen(cmd, stdout=open(out_path + ".server.log", "w"), stderr=subprocess.STDOUT)
    saved, done, written, spent, cut = struct.pack("<I", len(prompts)), 0, 0, 0.0, 0
    try:
        while True:
            assert proc.poll() is None and time.time() - t_start < 90, f"llama-server did not come up; see {out_path}.server.log"
            try:
                urllib.request.urlopen(url + "/health", timeout=5)
                break
            except OSError:  # 503 while it loads
                time.sleep(0.5)
        print(f"llama-server up in {time.time() - t_start:.1f} s", flush=True)
        for i, prompt in enumerate(prompts):
            longest = (len(prompt) + limit) * spent / max(written, 1)  # one token at a time, prompt too: on the safe side
            if i > 0 and time.time() - t_start + longest > seconds:
                print(f"stopped before prompt {i} of {len(prompts)}: it might take {longest:.0f} s, which would end past {seconds} s")
                break
            t1 = time.time()
            body = {"prompt": prompt, "n_predict": limit, "temperature": 0, "return_tokens": True, "cache_prompt": False}
            request = urllib.request.Request(url + "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(request, timeout=min(max(seconds - (t1 - t_start), 1), 3600)) as response:
                    r = json.load(response)
            except TimeoutError:
                print(f"stopped in prompt {i} of {len(prompts)}, past {seconds} s: it is not saved")
                break
            reply, t = r["tokens"], r["timings"]
            if r["stop_type"] == "eos":  # the token that ended the turn; the engine stops at the file's end token too
                ended = f"the end token {reply.pop()}"
            else:
                ended, cut = f"the {r['stop_type']}", cut + 1
            saved += struct.pack(f"<{1 + len(reply)}I", len(reply), *reply)
            Path(out_path).write_bytes(saved)  # after every prompt: a stopped run keeps what it has
            done, written, spent = done + 1, written + t["predicted_n"], spent + t["predicted_ms"] / 1000
            print(f"prompt {i}: {len(prompt)} tokens; reply {len(reply)} tokens, ended by {ended}; {time.time() - t1:.1f} s, {t['predicted_per_second']:.1f} tok/s written", flush=True)
    finally:
        proc.terminate()
        proc.wait()
    print(f"replies: {written} tokens in {spent:.1f} s = {written / max(spent, 1e-9):.2f} tok/s; {done} of {len(prompts)} prompts answered, {cut} stopped by the limit")


CHAT_PORT = 8297


def chat_body(t, effort, limit=1500):
    """A task as a chat-completions request: the question as the only message, the most likely token. Never
    waiting, keyhole_restart puts RAM and VRAM back first, so that a reply does not depend on the requests
    before it; exact, the server ignores it. KEYHOLE_TEMPERATURE: a draw at that temperature (top_p and top_k the server's)."""
    return {"messages": [{"role": "user", "content": t["question"]}], "reasoning_effort": effort, "max_tokens": int(limit), "temperature": float(os.environ.get("KEYHOLE_TEMPERATURE", 0)),
            "stream": True, "keyhole_restart": True}


def chat_requests(tasks_path, ids, out_path, *efforts):
    """OUT.json, the requests chat sends for tasks IDS at each EFFORT=PROMPTS.bin, and OUT.bin, the prompts llama.cpp
    made for them (tokenize-qwen): `engine servecheck MODEL OUT.json OUT.bin` says whether the server renders them so."""
    tasks, bodies, seqs = json.loads(Path(tasks_path).read_text()), [], []
    for spec in efforts:
        effort, prompts = spec.split("=", 1)
        prompts = read_seqs(prompts)
        for i in map(int, ids.split(",")):
            bodies.append(chat_body(tasks[i], effort))
            seqs.append(prompts[i])
    Path(out_path).write_text(json.dumps(bodies, indent=1, ensure_ascii=False), encoding="utf-8")
    write_seqs(Path(out_path).with_suffix(".bin"), seqs)
    print(f"{len(bodies)} requests -> {out_path} and their prompts -> {Path(out_path).with_suffix('.bin')}")


def ask(body, deadline, port=CHAT_PORT):
    """One streamed request: its id, the pieces of its reply as [seconds since sent, "r"easoning or "c"ontent,
    text], its finish_reason and usage. TimeoutError past the deadline: closing the connection stops the reply."""
    t0 = time.time()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=max(deadline - t0, 1))
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        r = conn.getresponse()
        assert r.status == 200, r.read()
        pieces, finish, usage, id = [], None, None, None
        for line in r:
            if time.time() > deadline:
                raise TimeoutError
            if not line.startswith(b"data: {"):
                continue
            chunk = json.loads(line[6:])
            choice, id = chunk["choices"][0], chunk["id"]
            for key, kind in (("reasoning_content", "r"), ("content", "c")):
                if choice["delta"].get(key):
                    pieces.append([round(time.time() - t0, 3), kind, choice["delta"][key]])
            finish, usage = choice["finish_reason"] or finish, chunk.get("usage", usage)
    finally:
        conn.close()
    return id, pieces, finish, usage


def chat_records(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()] if Path(path).exists() else []


def chat_left(tasks_path, ids, efforts, out_path):
    done = {(r["effort"], r["task"]) for r in chat_records(out_path)}
    print(sum((e, int(i)) not in done for e in efforts.split(",") for i in ids.split(",")))


SERVED = re.compile(r"(chatcmpl-\d+): (\d+) prompt tokens, \d+ kept, \d+ run in ([\d.]+) s .*?; (\d+) written in ([\d.]+) s(?:.*restarted first, \d+ experts read back in ([\d.]+) s)?")


def restarts(out_path):
    """Per record of OUT.jsonl, the seconds its request spent putting RAM and VRAM back (never waiting), from the
    server's lines in order (a request given up is logged as gone and has no record). 0 where there is none."""
    log = Path(out_path + ".server.log")
    lines = [m for line in (log.read_text(encoding="utf-8").splitlines() if log.exists() else []) if "went away" not in line and (m := SERVED.search(line))]
    return [float(m.group(6) or 0) for m in lines]


def chat(engine, tasks_path, ids, efforts, out_path, seconds, model, warm, *flags):
    """One rig job: starts `engine serve MODEL WARM FLAGS`, sends each task of IDS at each of EFFORTS (by effort,
    then task) not yet in OUT.jsonl while it might end within SECONDS of the start, appends one record each,
    stops the server. A task still running at SECONDS is not saved: the next job sends it again."""
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    start, tasks = time.time(), json.loads(Path(tasks_path).read_text())
    deadline, limit = start + float(seconds), 1500
    done = {(r["effort"], r["task"]) for r in chat_records(out_path)}
    todo = [(e, int(i)) for e in efforts.split(",") for i in ids.split(",") if (e, int(i)) not in done]
    log = []
    proc = subprocess.Popen([os.path.abspath(engine), "serve", model, warm, "--port", str(CHAT_PORT), *flags],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
    threading.Thread(target=lambda: log.extend(proc.stdout), daemon=True).start()
    per_token, n = 1 / 17, 0  # seconds a written token takes, before one is measured
    try:
        while True:  # the port is bound before the model loads: /v1/models answers once it has
            assert proc.poll() is None and time.time() < deadline, "the server did not come up:\n" + "".join(log)
            try:
                conn = http.client.HTTPConnection("127.0.0.1", CHAT_PORT, timeout=5)
                conn.request("GET", "/v1/models")
                served = json.loads(conn.getresponse().read())["data"][0]["id"]
                break
            except OSError:
                time.sleep(0.3)
        assert served == Path(model).stem, f"another server answers on port {CHAT_PORT}: {served}"
        print(f"server up after {time.time() - start:.1f} s; {len(todo)} requests to send")
        for effort, i in todo:
            if n and time.time() + limit * per_token + 5 > deadline:  # the longest reply it might write, and its prompt
                print(f"stopped before task {i} at {effort}: a whole reply might end past {seconds} s")
                break
            t0 = time.time()
            try:
                id, pieces, finish, usage = ask(chat_body(tasks[i], effort, limit), deadline)
            except (TimeoutError, OSError) as e:
                print(f"stopped in task {i} at {effort} ({type(e).__name__}), past {seconds} s or the server gone: it is not saved")
                break
            wall = time.time() - t0
            for _ in range(20):  # the server writes a request's log line just before the reply's last chunk
                seen = {m.group(1): m.groups()[1:] for line in list(log) if (m := SERVED.search(line))}
                if id in seen:
                    break
                time.sleep(0.05)
            _, prompt_s, written, reply_s, _ = seen.get(id, (0, 0, 0, 0, None))
            if int(written):
                per_token, n = float(reply_s) / int(written), n + 1
            r = {"task": i, "family": tasks[i]["family"], "level": tasks[i]["level"], "effort": effort, "finish": finish,
                 "prompt_tokens": usage["prompt_tokens"], "tokens": usage["completion_tokens"] - (finish != "length"),  # the end token left out, as the engine's files leave it
                 "seconds": round(wall, 2), "prompt_s": float(prompt_s), "reply_s": float(reply_s), "pieces": pieces}
            with open(out_path, "a", encoding="utf-8", newline="\n") as out:
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"task {i} {tasks[i]['family']} at {effort}: {r['prompt_tokens']} prompt tokens in {r['prompt_s']:.1f} s, {r['tokens']} written, {finish}, {wall:.1f} s in all")
    finally:
        proc.terminate()
        proc.wait()
        Path(out_path + ".server.log").open("a", encoding="utf-8").write("".join(log))


def chat_verdict(t, r):
    """The verdict of a chat record and when the right answer first stands in its reply: (verdict, pieces, seconds).
    The judge is the token files' (`judge`): the limit reached is cut off; the answer is the content, what the
    server read after the reasoning."""
    content = "".join(p[2] for p in r["pieces"] if p[1] == "c")
    got = None if r["finish"] == "length" else answer_of(t, content, "")
    right = t["answer"] if t["kind"] == "list" else [t["answer"]]
    verdict = "cut off" if r["finish"] == "length" else "malformed" if got is None else "correct" if got == right else "wrong"
    text, ends = b"", []
    for p in r["pieces"]:
        text += p[2].encode()
        ends.append(len(text))
    m = (pattern := written_as(t, right)) and re.search(pattern, text)
    k = m and next(k for k, end in enumerate(ends) if end >= m.end())
    return verdict, m and k + 1, m and r["pieces"][k][0]


def chat_score(tasks_path, out_path, control=None, control_tok_s=31.0):
    """Per effort: the verdicts, tokens and seconds to the right answer and to the end. Tokens to the right answer
    count the reply's pieces up to it, scaled to its tokens (a piece is a token, but for text held back at a tag).
    CONTROL: the control's `table` lines for the same tasks at effort low, its seconds at CONTROL_TOK_S."""
    tasks, records = json.loads(Path(tasks_path).read_text()), chat_records(out_path)
    back = restarts(out_path)
    assert len(back) == len(records), f"{len(back)} requests in the server's log for {len(records)} records"
    rows, restarting = {}, {}
    for r, s in zip(records, back):
        verdict, at, at_s = chat_verdict(tasks[r["task"]], r)
        scale = r["tokens"] / max(len(r["pieces"]), 1)
        rows.setdefault(r["effort"], []).append((r["task"], r["family"], verdict, at and round(at * scale), r["tokens"], at_s, r["seconds"]))
        restarting[r["effort"]] = restarting.get(r["effort"], 0) + s
    if control:
        lines = {d["task"]: d for d in map(json.loads, Path(control).read_text(encoding="utf-8").splitlines())}
        ids = sorted({r["task"] for r in records})
        rows["control, low"] = [(i, lines[i]["family"], lines[i]["verdict"], lines[i]["right_at"], lines[i]["tokens"],
                                 lines[i]["right_at"] and round(lines[i]["right_at"] / float(control_tok_s), 1), round(lines[i]["tokens"] / float(control_tok_s), 1)) for i in ids]
    for name, rs in rows.items():
        print(f"\n{name}\n{'task':>4} {'family':10} {'verdict':10} {'right at':>8} {'tokens':>7} {'right at s':>10} {'seconds':>8}")
        for row in rs:
            print(f"{row[0]:4} {row[1]:10} {row[2]:10} {str(row[3]):>8} {row[4]:7} {str(row[5]):>10} {row[6]:8}")
        v = [row[2] for row in rs]
        right = [row[3] for row in rs if row[3] is not None]
        print(f"solved {v.count('correct')}, wrong {v.count('wrong')}, cut off {v.count('cut off')}, malformed {v.count('malformed')}; "
              f"tokens to the right answer {sum(right)} ({len(right)} tasks), to the end {sum(row[4] for row in rs)}; seconds {sum(row[6] for row in rs):.1f}, a task {sum(row[6] for row in rs) / len(rs):.1f}")
        if restarting.get(name):  # seconds the server spent putting RAM and VRAM back first: the yardstick's, not a user's
            print(f"  of them putting RAM and VRAM back first {restarting[name]:.1f}; without that, a task {(sum(row[6] for row in rs) - restarting[name]) / len(rs):.1f}")


def chat_same(tasks_path, a_path, b_path):
    """Per request of run B, against the same request in run A: both final answers, whether they are the same,
    and whether the whole reply is, else at which character of it the two first part."""
    tasks = json.loads(Path(tasks_path).read_text())
    text = lambda r: "".join(p[2] for p in r["pieces"])
    answer = lambda r: None if r["finish"] == "length" else answer_of(tasks[r["task"]], "".join(p[2] for p in r["pieces"] if p[1] == "c"), "")
    a = {(r["effort"], r["task"]): r for r in chat_records(a_path)}
    same = 0
    for r in chat_records(b_path):
        o = a.get((r["effort"], r["task"]))
        if not o:
            continue
        ta, tb = text(o), text(r)
        part = next((k for k, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb)))
        same += answer(o) == answer(r)
        print(f"{r['effort']:7} {r['task']:3} {r['family']:8} {'same answer' if answer(o) == answer(r) else 'ANOTHER answer'}: {answer(o)} / {answer(r)}; "
              f"{'the same reply' if ta == tb else f'replies part at character {part} of {len(ta)} / {len(tb)}'}")
    print(f"the same final answer in {same} requests")


def rest(prompts_path, rest_path, *outs):
    prompts = read_seqs(prompts_path)
    done = sum(len(read_seqs(o)) for o in outs)
    write_seqs(rest_path, prompts[done:])
    print(f"{done} of {len(prompts)} prompts answered; the other {len(prompts) - done} -> {rest_path}")


def raw(tokens, ids):
    """Token ids -> bytes. The vocabulary is stored GPT-2 style, as in engine/src/gguf.rs `text`."""
    out = bytearray()
    for i in ids:
        for c in map(ord, tokens[i]):
            out.append(c if c < 256 else c - 256 if c <= 288 else c - 289 + 127 if c <= 322 else 173 if c == 323 else ord("?"))
    return bytes(out)


def decode(tokens, ids):
    return raw(tokens, ids).decode("utf-8", "replace")


def answer_of(t, text, final=FINAL):
    """What the final answer says, read as the task's kind (a list), or None if there is no final
    message or no answer of the asked form in it. The answer is what follows the last `final`
    (gpt-oss's final channel, or Qwen's end of reasoning), up to a special token; with `final`
    empty, the whole reply (Qwen with its reasoning closed in the prompt)."""
    if final not in text:
        return None
    said = re.findall(r"answer\W{0,3}:(.*)", (text.rsplit(final, 1)[1] if final else text).split("<|")[0], re.I)
    if not said:
        return None
    said, kind = said[-1], t["kind"]
    if kind == "int":
        return [int(x.replace(",", "")) for x in re.findall(r"-?\d{1,3}(?:,\d{3})+(?!\d)|-?\d+", said)][-1:] or None
    if kind == "list":
        return [int(x) for x in re.findall(r"-?\d+", said)] or None
    if kind == "date":
        return re.findall(r"\d{4}-\d{2}-\d{2}", said)[-1:] or None
    if kind == "str":  # the letters may come split by spaces ("pvrzpd e i e")
        return re.findall(r"[a-z]+", re.sub(r"\s+", "", said.lower()))[:1] or None
    got = [c for c in t["choices"] if re.search(rf"\b{c}\b", said, re.I)]  # one of the choices, and only one, as a whole word
    return got if len(got) == 1 else None


def judge(t, reply, tokens, limit, final=FINAL):
    """'correct', 'wrong', 'cut off' (the reply reached the token limit), or 'malformed' (no
    final message, or no answer of the asked form in it: `answer_of`)."""
    if len(reply) >= limit:
        return "cut off"
    got = answer_of(t, decode(tokens, reply), final)
    if got is None:
        return "malformed"
    return "correct" if got == (t["answer"] if t["kind"] == "list" else [t["answer"]]) else "wrong"


def written_as(t, value):
    """`value` (as answer_of gives it) as a model writes it on the way, a pattern of bytes: digits with or
    without thousands commas, numbers of a list or letters of a string with separators between them.
    None for a choice, which any reply names."""
    kind = t["kind"]
    if kind == "int":
        return rb"(?<!\d)" + rb"[, ]?".join(re.escape(c.encode()) for c in str(value[0])) + rb"(?!\d)"
    if kind == "list":
        return rb"(?<!\d)" + rb"\D{1,4}".join(str(n).encode() for n in value) + rb"(?!\d)"
    if kind == "date":
        return re.escape(value[0].encode())
    if kind == "str":
        return rb"[\s,\-]{0,3}".join(re.escape(c.encode()) for c in value[0])
    return None


def stands(t, value, tokens, reply):
    """After how many tokens of the reply `value` first stands in it (`written_as`), or None."""
    pattern = written_as(t, value)
    m = pattern and re.search(pattern, raw(tokens, reply))
    if not m:
        return None
    ends = itertools.accumulate(len(raw(tokens, [i])) for i in reply)
    return next(k for k, end in enumerate(ends, 1) if end >= m.end())


def table(tasks_path, vocab_path, limit, files, out_path):
    """Per task, one JSON line: the reply's tokens and text, its verdict at LIMIT, after how many
    tokens its final answer first stands in it ("answer_at") and the right answer ("right_at")."""
    tasks = json.loads(Path(tasks_path).read_text())
    vocab = json.loads(Path(vocab_path).read_text())
    tokens, final = vocab["tokens"], vocab.get("final", FINAL)
    with open(out_path, "w", encoding="utf-8", newline="\n") as out:
        for i, (t, r) in enumerate(zip(tasks, replies(files))):
            text, right = decode(tokens, r), t["answer"] if t["kind"] == "list" else [t["answer"]]
            given = None if len(r) >= int(limit) else answer_of(t, text, final)
            out.write(json.dumps({"task": i, "family": t["family"], "level": t["level"], "tokens": len(r), "verdict": judge(t, r, tokens, int(limit), final),
                                  "answer_at": given and stands(t, given, tokens, r), "right_at": stands(t, right, tokens, r), "reply": text}, ensure_ascii=False) + "\n")
    print(f"{i + 1} tasks -> {out_path}")


Z = statistics.NormalDist().inv_cdf(0.975)


def wilson(k, n):
    """95% interval of a share k / n."""
    p, z2 = k / n, Z * Z
    mid, half = (p + z2 / (2 * n)) / (1 + z2 / n), Z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return mid - half, mid + half


def mcnemar(b, c):
    """Exact two-sided p of b tasks solved only by one model against c solved only by the other."""
    return min(1.0, 2 * sum(math.comb(b + c, i) for i in range(min(b, c) + 1)) / 2 ** (b + c))


def detectable(psi, n, power=0.8):
    """The smallest difference in the share solved that n paired tasks detect (McNemar, 5% two-sided,
    at the given power) when a share psi of the tasks is solved by one of the two only (Connor 1987).
    Infinite when the formula asks for more than psi, which no difference can reach: too few tasks.
    Checked by simulation with the exact test: at 14 or more expected discordant tasks it finds
    such a difference 76 to 78% of the time, not 80%; at 5 it does not hold at all."""
    za, zb, d = Z, statistics.NormalDist().inv_cdf(power), 0.0
    for _ in range(100):
        d = (za * math.sqrt(psi) + zb * math.sqrt(max(psi - d * d, 0.0))) / math.sqrt(n)
    return d if d < psi else math.inf


def needed(psi, d, power=0.8):
    """Paired tasks needed to detect a difference d, the other way round (Connor 1987)."""
    return math.ceil((Z * math.sqrt(psi) + statistics.NormalDist().inv_cdf(power) * math.sqrt(psi - d * d)) ** 2 / d**2 - 1e-9)


def found(n, psi, d):
    """The chance that the exact test finds a real difference d (p < 0.05, in the right direction)
    with n paired tasks of which a share psi is solved by one of the two only. Enumerated, no formula."""
    better = (psi + d) / 2 / psi  # of a task only one of the two solves, the chance that it is the better one's
    total = 0.0
    for m in range(n + 1):
        some = math.comb(n, m) * psi**m * (1 - psi) ** (n - m)
        for b in range(m // 2 + 1, m + 1):
            if some > 1e-13 and mcnemar(b, m - b) < 0.05:
                total += some * math.comb(m, b) * better**b * (1 - better) ** (m - b)
    return total


def can_show(*sizes):
    """What the yardstick can show with each number of tasks (results/archive/quality.md)."""
    for n in map(int, sizes or (70, 175)):
        print(f"{n} tasks")
        # 0.29: the share solved by one only between the two exact models, and 20 points their gap.
        print("  ahead of exact gpt-oss-20b (Rule 2):", ", ".join(f"by {d:.0%}: {found(n, 0.29, d):.0%}" for d in (0.20, 0.15, 0.10)))
        for d in (0.10, 0.05):
            shares = [s for s in (0.05, 0.10, 0.15, 0.20, 0.25) if s >= d]
            print(f"  a loss of {d:.0%} against exact gpt-oss-120b:", ", ".join(f"share {s:.2f}: {found(n, s, d):.0%}" for s in shares))


def replies(files):
    return [r for f in files.split(",") for r in read_seqs(f)]


def score(tasks_path, vocab_path, limit, *runs):
    tasks = json.loads(Path(tasks_path).read_text())
    v, limit = json.loads(Path(vocab_path).read_text()), int(limit)
    tokens, final = v["tokens"], v.get("final", FINAL)
    runs = [r.split("=", 1) for r in runs]
    # NAME@TOKENS: this run judged at its own limit (equal seconds for models of unequal speed), under the one it was made with
    limits = {name: int(name.partition("@")[2] or limit) for name, _ in runs}
    got = {name: replies(files) for name, files in runs}
    n = min(len(r) for r in got.values())
    tasks = tasks[:n]
    verdict = {name: [judge(t, r, tokens, limits[name], final) for t, r in zip(tasks, rs)] for name, rs in got.items()}
    groups = {}
    for i, t in enumerate(tasks):
        groups.setdefault(f"{t['family']}:{t['level']}", []).append(i)
    groups["all"] = list(range(n))
    print(f"{n} tasks, token limit {limit if len(set(limits.values())) == 1 else ', '.join(f'{k} {L}' for k, L in limits.items())}")
    for name, v in verdict.items():
        print(f"\n{name}\n{'family:level':14} {'tasks':>5} {'solved':>7} {'95% interval':>14} {'wrong':>6} {'cut off':>8} {'malformed':>10} {'reply tokens':>13}")
        for g, ids in groups.items():
            k = [v[i] for i in ids]
            lo, hi = wilson(k.count("correct"), len(k))
            mean = sum(len(got[name][i]) for i in ids) / len(ids)
            print(f"{g:14} {len(k):5} {k.count('correct') / len(k):7.0%} {f'{lo:.0%} to {hi:.0%}':>14} {k.count('wrong'):6} {k.count('cut off'):8} {k.count('malformed'):10} {mean:13.0f}")
    names = list(verdict)
    for x in range(len(names)):
        for y in range(x + 1, len(names)):
            a, b = names[x], names[y]
            print(f"\n{b} against {a}, the same {n} tasks\n{'family:level':14} {'tasks':>5} {'both':>5} {f'only {a}':>12} {f'only {b}':>12} {'neither':>8} {'difference':>11} {'p':>8}")
            for g, ids in groups.items():
                sa = [verdict[a][i] == "correct" for i in ids]
                sb = [verdict[b][i] == "correct" for i in ids]
                only_a = sum(p and not q for p, q in zip(sa, sb))
                only_b = sum(q and not p for p, q in zip(sa, sb))
                both = sum(p and q for p, q in zip(sa, sb))
                print(f"{g:14} {len(ids):5} {both:5} {only_a:12} {only_b:12} {len(ids) - both - only_a - only_b:8} {(only_b - only_a) / len(ids):+11.1%} {mcnemar(only_a, only_b):8.2g}")
            d, psi = (only_b - only_a) / n, (only_a + only_b) / n
            half = Z * math.sqrt(only_a + only_b - (only_b - only_a) ** 2 / n) / n
            print(f"difference {d:+.1%} (95% interval {d - half:+.1%} to {d + half:+.1%}), McNemar exact p = {mcnemar(only_a, only_b):.2g}")
            for p, q in ((a, b), (b, a)):  # each task by its number in TASKS.json, and what the other model did
                print(f"only {p}: " + ", ".join(f"{i} {tasks[i]['family']} ({verdict[q][i]})" for i in range(n) if verdict[p][i] == "correct" != verdict[q][i]))
            print(f"replies that differ in any token: {sum(p != q for p, q in zip(got[a], got[b]))} of {n}")
            print(f"solved by one only: {psi:.1%} of tasks. Smallest difference found 80% of the time at p < 0.05, with that share:")
            print("  " + ", ".join(f"{m} tasks {detectable(psi, m):.1%}".replace("inf%", "none") for m in (n, 100, 200, 400, 800, 1600)))
            if psi > 0.03:  # no difference larger than psi can occur
                print("  tasks needed for a difference of " + ", ".join(f"{d:.0%}: {needed(psi, d)}" for d in (0.03, 0.05, 0.10) if d < psi))


def show(tasks_path, vocab_path, limit, files, family=None, category=None):
    tasks = json.loads(Path(tasks_path).read_text())
    vocab = json.loads(Path(vocab_path).read_text())
    tokens = vocab["tokens"]
    for t, r in zip(tasks, replies(files)):
        v = judge(t, r, tokens, int(limit), vocab.get("final", FINAL))
        if (family in (None, t["family"])) and (category in (None, v)):
            print(f"=== {t['family']}:{t['level']} {v}, {len(r)} tokens, want {t['answer']}\n{t['question']}\n--- reply\n{decode(tokens, r)}\n")


def check():
    assert len(ELEMENTS) == 118 and ELEMENTS[25] == "iron" and ELEMENTS[78] == "gold" and ELEMENTS[91] == "uranium"
    for f in FAMILIES:
        for level in range(1, 11):
            for i in range(30):
                FAMILIES[f](random.Random(f"check/{f}/{level}/{i}"), level)
    # GPT-2 byte characters: U+0120 is a space, U+010A a newline; '!' stands for itself.
    assert decode(["Hello", "\u0120world", "\u010a", "!"], [0, 1, 3, 2]) == "Hello world!\n"
    chars = [chr(c) for c in range(256)]  # a vocabulary of one token per character
    verdict = lambda t, reply, limit=999: judge(t, [ord(c) for c in reply], chars, limit)
    t = {"answer": 1234, "kind": "int"}
    for reply, want in [("**Answer:** 1,234", "correct"), ("Answer: 1234.", "correct"), ("Answer: 1235", "wrong"), ("1234", "malformed")]:
        assert verdict(t, f"<|channel|>analysis<|message|>x<|end|><|start|>assistant{FINAL}{reply}<|return|>") == want, reply
    assert verdict(t, "<|channel|>analysis<|message|>Answer: 1234") == "malformed"
    assert verdict(t, f"{FINAL}Answer: 1234", len(f"{FINAL}Answer: 1234")) == "cut off"
    t = {"answer": "Yes", "kind": "choice", "choices": ["Yes", "No"]}
    assert [verdict(t, f"{FINAL}Answer: {s}") for s in ("Yes", "no", "Yes or No")] == ["correct", "wrong", "malformed"]
    assert verdict({"answer": [3, 10, 25], "kind": "list"}, f"{FINAL}Answer: 3, 10, 25") == "correct"
    assert verdict({"answer": "2031-07-04", "kind": "date"}, f"{FINAL}Answer: **2031-07-04**") == "correct"
    assert verdict({"answer": "cba", "kind": "str"}, f'{FINAL}Answer: "cba"') == "correct"
    assert [verdict({"answer": "cbaed", "kind": "str"}, f"{FINAL}Answer: {s}") for s in ("cb a ed", "cbaed (reversed)", "cbade")] == ["correct"] * 2 + ["wrong"]
    # Qwen: the reply starts inside the reasoning (the prompt ends with <think>); only what follows </think> counts.
    qwen = lambda t, reply, limit=999: judge(t, [ord(c) for c in reply], chars, limit, THINK_END)
    t = {"answer": 1234, "kind": "int"}
    assert qwen(t, "Answer: 1235 is a first guess.\n</think>\n\n**Answer:** 1234") == "correct"
    assert qwen(t, "So Answer: 1234\n</think>\n\nThe product is large.") == "malformed"
    assert qwen(t, "Answer: 1234 but still thinking") == "malformed"
    assert qwen(t, f"{FINAL}Answer: 1234") == "malformed"  # the other format's marker does not count
    assert judge(t, [ord(c) for c in "1000 + 234 = 1234\n\nAnswer: 1234"], chars, 999, "") == "correct"  # reasoning closed in the prompt
    # Where an answer first stands, in tokens (here one per character), as a model writes it on the way.
    at = lambda t, value, reply: stands(t, value, chars, [ord(c) for c in reply])
    assert at(t, [1234], "so 1,234 then 1234") == 8 and at(t, [1234], "12345 and 11234") is None
    assert at({"kind": "list"}, [3, 10, 25], "3, 10,\n25") == 9 and at({"kind": "list"}, [3, 10], "13, 10") is None
    assert at({"kind": "str"}, ["cba"], "c b a") == 5 and at({"kind": "date"}, ["2031-07-04"], "is 2031-07-04") == 13
    # The chat client against a stand-in for `engine serve` that streams a reply as it does: reasoning, then content.
    import http.server
    chunks = [{"reasoning_content": "So 12"}, {"reasoning_content": "34 it is."}, {"content": "Answer: 1,234"}]

    class Stub(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            assert json.loads(self.rfile.read(int(self.headers["Content-Length"])))["stream"] is True
            self.send_response(200)
            self.end_headers()
            for d in chunks:
                self.wfile.write(b"data: " + json.dumps({"id": "chatcmpl-1", "choices": [{"delta": d, "finish_reason": None}]}).encode() + b"\n\n")
            last = {"id": "chatcmpl-1", "choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 9, "completion_tokens": 4}}
            self.wfile.write(b"data: " + json.dumps(last).encode() + b"\n\ndata: [DONE]\n\n")

        def log_message(self, *args):
            pass

    stub = http.server.HTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=stub.handle_request, daemon=True).start()
    id, pieces, finish, usage = ask(chat_body({"question": "?"}, "low"), time.time() + 10, stub.server_address[1])
    assert (id, [p[1:] for p in pieces], finish, usage["completion_tokens"]) == ("chatcmpl-1", [["r", "So 12"], ["r", "34 it is."], ["c", "Answer: 1,234"]], "stop", 4)
    r = {"pieces": pieces, "finish": finish}
    assert chat_verdict(t, r)[:2] == ("correct", 2) and chat_verdict({"answer": 1235, "kind": "int"}, r)[:2] == ("wrong", None)
    assert chat_verdict(t, r | {"finish": "length"})[0] == "cut off" and chat_verdict(t, r | {"pieces": pieces[:2]})[0] == "malformed"
    lo, hi = wilson(5, 10)
    assert abs(lo - 0.2366) < 1e-3 and abs(hi - 0.7634) < 1e-3
    assert abs(mcnemar(0, 10) - 2 / 1024) < 1e-12 and mcnemar(5, 5) == 1.0
    n = 200
    d = detectable(0.2, n)  # plugging it back into Connor's sample size gives n again
    assert abs((Z * math.sqrt(0.2) + statistics.NormalDist().inv_cdf(0.8) * math.sqrt(0.2 - d * d)) ** 2 / d**2 - n) < 1e-6
    assert needed(0.2, d) == n
    assert detectable(0.07, 70) == math.inf  # 5 discordant tasks: even 5 to 0 is not significant
    assert found(6, 1.0, 1.0) == 1.0 and found(5, 1.0, 1.0) == 0.0  # 6 to 0 is significant (p = 0.031), 5 to 0 is not
    assert abs(found(70, 0.29, 0.20) - 0.8794) < 1e-3
    print("self-check passed")


if __name__ == "__main__":
    commands = {"make": make, "vocab": vocab, "tokenize": tokenize, "tokenize-qwen": tokenize_qwen, "llama": llama, "rest": rest, "score": score,
                "show": show, "table": table, "power": can_show, "check": check,
                "chat-requests": chat_requests, "chat": chat, "chat-left": chat_left, "chat-score": chat_score, "chat-same": chat_same}
    commands[sys.argv[1]](*sys.argv[2:])
