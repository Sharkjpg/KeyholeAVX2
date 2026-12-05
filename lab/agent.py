"""A yardstick of what a coding agent needs from the model, asked through `engine serve`.

`lab/tasks.py` asks one question and reads one reply. A coding agent needs more: calls to tools that are
well-formed and right, the right tool among several, several steps in order, code read correctly, exact
edits. Here a seeded program makes each task (a small project held in memory, a request, and what a right
outcome is), and this driver plays the agent's side: it sends the request to `engine serve` as an OpenAI
chat-completions request with five tools declared, runs the model's calls on the files in memory, sends
the results back, and judges the end. Nothing the model writes is executed, no real file is read or
written for it, and no network is used but the local server.

    python lab/agent.py make SEED N OUT.json [FAMILY:LEVEL ...]   # N tasks per family and level (default: TEST)
    python lab/agent.py job ENGINE MODEL.gguf WARM.bin TASKS.json OUT.jsonl SECONDS [ENGINE FLAGS]   # one rig job
    python lab/agent.py left TASKS.json OUT.jsonl                  # how many tasks OUT.jsonl lacks
    python lab/agent.py score TASKS.json NAME=OUT.jsonl [NAME=OUT.jsonl ...]
    python lab/agent.py cost OUT.jsonl [FASTER]                    # seconds per task, and a whole run's rig time
    python lab/agent.py show TASKS.json OUT.jsonl [FAMILY] [VERDICT]
    python lab/agent.py wire TASKS.json INDEX                      # a task's first request, as it is sent
    python lab/agent.py power [N ...]                              # what N paired tasks can show (default: 60)
    python lab/agent.py check                                      # self-check, without a server

`bash lab/agent.sh` runs `job` as rig jobs until every task is done.

A task ends with the model's first reply that calls no tool, and is judged then: the number on its last
"Answer:" line, the files as the model's edits left them, or the issues it filed. It ends earlier, in a
category of its own, at a reply cut by the token limit, a call whose arguments are not a JSON object, a
call to a tool that was not declared, or a conversation the server refuses (too long for its context, or
another error); and after `steps` requests without an end, where files or issues already right count as
solved and anything else as "too many steps". A call with missing or wrong arguments gets
the tool's error message back, as a coding agent's tool would answer it, and the task goes on.
"""
import difflib
import http.client
import json
import math
import os
import random
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

from tasks import NAMES, ORDINAL, Z, found, mcnemar, needed, program, wilson

PORT = 8093
DATE = "2026-11-25"  # the date in the system message, the same on every run (keyhole_date)
LIMIT = 1000  # max_tokens of each request
EFFORT = "low"
SYSTEM = ("You work on a software project through the tools: its files can be reached only through them. "
          "Do what the user asks. Change files only with edit_file. "
          "When you are done, reply with a short last message without calling a tool.")


def tool(name, description, required, **properties):
    return {"type": "function", "function": {"name": name, "description": description,
                                             "parameters": {"type": "object", "properties": properties, "required": required}}}


TEXT = {"type": "string"}
TOOLS = [
    tool("list_files", "List the project's files.", [], dir={"type": "string", "description": "only those under this directory"}),
    tool("read_file", "Read a file.", ["path"], path=TEXT),
    tool("search", "Find the lines that contain a text, in all files.", ["text"], text=TEXT),
    tool("edit_file", "Replace text in a file. old must occur exactly once in it.", ["path", "old", "new"], path=TEXT, old=TEXT, new=TEXT),
    tool("create_issue", "File an issue in the bug tracker.", ["title", "priority"], title=TEXT,
         priority={"type": "string", "enum": ["low", "medium", "high"]}, labels={"type": "array", "items": TEXT}, assignee=TEXT),
]
VERDICTS = ["solved", "wrong", "no answer", "cut off", "bad json", "no such tool", "too many steps", "too long", "refused"]

# The tools, on a state {"files": {path: text}, "issues": [...]}. Each returns the text the model is sent.


def norm(path):
    """A path as the model may write it ("./src/a.py", "/src/a.py") to the one the project knows."""
    path = path.strip().replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.strip("/")


def strings(args, *names):
    """The arguments `names` if each is a string, else the error to send back."""
    for name in names:
        if not isinstance(args.get(name), str):
            return f"error: the argument {name} (a string) is missing"
    return None


def list_files(state, args):
    under = norm(args.get("dir") or "") if isinstance(args.get("dir", ""), str) else None
    if under is None:
        return "error: dir is a string"
    found_ = [p for p in sorted(state["files"]) if under in ("", ".") or p.startswith(under + "/")]
    return "\n".join(found_) if found_ else f"no files under {under}"


def read_file(state, args):
    path = norm(args["path"]) if isinstance(args.get("path"), str) else None
    if path is None:
        return "error: the argument path (a string) is missing"
    return state["files"][path] if path in state["files"] else f"error: no such file: {path}"


def search(state, args):
    if error := strings(args, "text"):
        return error
    if not args["text"]:
        return "error: text is empty"
    lines = [f"{p}:{i}: {line}" for p in sorted(state["files"]) for i, line in enumerate(state["files"][p].split("\n"), 1) if args["text"] in line]
    return "\n".join(lines[:30] + ([f"... and {len(lines) - 30} more"] if len(lines) > 30 else [])) or "no line contains it"


def edit_file(state, args):
    if error := strings(args, "path", "old", "new"):
        return error
    path, old = norm(args["path"]), args["old"]
    if path not in state["files"]:
        return f"error: no such file: {path}"
    if not old:
        return "error: old is empty"
    times = state["files"][path].count(old)
    if times != 1:
        return f"error: old occurs {times} times in {path}" + ("; give more of the text around it, so that it occurs once" if times else "")
    state["files"][path] = state["files"][path].replace(old, args["new"])
    return f"ok: {path} edited"


def create_issue(state, args):
    if error := strings(args, "title", "priority"):
        return error
    if args["priority"] not in ("low", "medium", "high"):
        return "error: priority is low, medium or high"
    labels, assignee = args.get("labels") or [], args.get("assignee") or ""
    if not (isinstance(labels, list) and all(isinstance(x, str) for x in labels) and isinstance(assignee, str)):
        return "error: labels is a list of strings, assignee a string"
    state["issues"].append({"title": args["title"].strip(), "priority": args["priority"], "labels": sorted(labels), "assignee": assignee.strip()})
    return json.dumps({"id": 100 + len(state["issues"])})


RUN = {f.__name__: f for f in (list_files, read_file, search, edit_file, create_issue)}

# Families: (random generator, level) -> a task. Higher levels are harder.

PACKAGES = "core net util data api jobs auth web".split()
NOUNS = "orders users prices headers tokens records reports invoices messages sessions accounts tickets batches events".split()
VERBS = "load parse format build check count merge split send fetch sort scale clean encode collect filter".split()


def paths(rng, k):
    return rng.sample([f"{p}/{n}.py" for p in PACKAGES for n in NOUNS], k)


def module(path):
    return path[:-3].replace("/", ".")


def functions(rng, k):
    return rng.sample([f"{v}_{n}" for v in VERBS for n in NOUNS], k)


def made(request, files, kind, want, solution):
    """A task. solution: the calls (name, arguments) and the last message of one right way to do it. Steps:
    the requests allowed, four more than that way takes, so that only a model that has lost its way runs out."""
    return {"request": request, "files": files, "kind": kind, "want": want, "solution": solution, "steps": len(solution) + 4}


ASK = 'Reply with "Answer: " followed by the number.'
AREAS = ["The login page", "The search bar", "The settings dialog", "CSV export", "The sidebar", "Dark mode", "The upload form",
         "Password reset", "The invoice PDF", "Push notifications", "The billing page", "The audit log"]
FAULTS = ["crashes on empty input", "is slow with large files", "shows the wrong time zone", "ignores the language setting",
          "breaks on small screens", "loses unsaved changes", "has a typo in its heading", "times out behind a proxy",
          "logs passwords in plain text", "freezes after an hour"]
LABELS = "bug ui backend docs performance security mobile".split()
PRIORITIES = ["low", "medium", "high"]


def issue(rng, level):
    """File issues described in prose: one call each, with arguments taken from the request."""
    n, fields, fixes, refs = [(1, 2, 0, 0), (1, 3, 0, 0), (1, 4, 0, 0), (1, 4, 1, 0), (2, 4, 0, 0), (2, 4, 1, 0), (3, 4, 1, 0), (3, 4, 2, 0),
                              (3, 4, 1, 2), (4, 4, 2, 3)][level - 1]
    want, said = [], []
    for k, title in enumerate(rng.sample([f"{a} {f}" for a in AREAS for f in FAULTS], n)):
        it = {"title": title, "priority": rng.choice(PRIORITIES), "labels": sorted(rng.sample(LABELS, 2)) if fields >= 4 else [],
              "assignee": rng.choice(NAMES) if fields >= 3 else ""}
        same = (rng.choice(["priority", "labels", "assignee"]), rng.randrange(k)) if 0 < k <= refs else (None, 0)  # a field said as "the same as the first"
        if same[0]:
            it[same[0]] = want[same[1]][same[0]]
        fixed = "priority" if k < fixes and (fields < 3 or rng.random() < 0.5) else "assignee" if k < fixes else None
        fixed = {"priority": "assignee", "assignee": "priority"}[fixed] if fixed and fixed == same[0] else fixed  # a correction is of a value said
        text = f'{"titled" if n == 1 else "is titled"} "{title}", with {it["priority"]} priority'
        if fixed == "priority":
            wrong = rng.choice([p for p in PRIORITIES if p != it["priority"]])
            text = text.replace(f"{it['priority']} priority", f"{wrong} priority (sorry, I mean {it['priority']} priority)")
        if same[0] == "priority":
            text = text.replace(f"{it['priority']} priority", f"the same priority as the {ORDINAL[same[1]]}")
        if it["labels"]:
            text += f", the same labels as the {ORDINAL[same[1]]}" if same[0] == "labels" else f", the labels {it['labels'][0]} and {it['labels'][1]}"
        if it["assignee"]:
            text += f", assigned to the same person as the {ORDINAL[same[1]]}" if same[0] == "assignee" else f", assigned to {it['assignee']}"
        if fixed == "assignee":
            wrong = rng.choice([a for a in NAMES if a != it["assignee"]])
            text = text.replace(f"assigned to {it['assignee']}", f"assigned to {wrong}. No wait, {wrong} is away this week, so assign it to {it['assignee']} instead")
        want.append(it)
        said.append(f"File an issue {text}." if n == 1 else f"The {ORDINAL[k]} {text}.")
    request = " ".join(said) if n == 1 else f"File {['two', 'three', 'four'][n - 2]} issues in the tracker. " + " ".join(said)
    calls = [("create_issue", {"title": w["title"], "priority": w["priority"]} | ({"labels": w["labels"]} if w["labels"] else {})
              | ({"assignee": w["assignee"]} if w["assignee"] else {})) for w in want]
    return made(request, {}, "issues", want, calls + ["Done."])


KEYS = "retries timeout limit depth delay width".split()
TAGS = "FAST SLOW SAFE SHORT LONG SMALL LARGE LOW HIGH STRICT LOOSE QUICK SOFT HARD BASE TOP".split()
FIRST = "items path session data".split()
HELPERS = "send store emit wrap record".split()


def read(rng, level):
    """Read a module through a tool and answer a question about its code: a default value, or a sum of them."""
    k, total, named = [(2, False, False), (4, False, False), (6, False, False), (8, False, False), (4, True, False), (6, True, False), (8, True, False),
                       (8, False, True), (8, True, True), (12, True, True)][level - 1]
    path, names = paths(rng, 1)[0], functions(rng, k)
    pool = rng.sample(KEYS, 3)  # every function takes two of these three: the names repeat
    defaults, source = [], [f'"""Helpers for the {path.split("/")[1][:-3]}."""\nfrom .base import {", ".join(HELPERS)}']
    tags, constants = {key: rng.sample(TAGS, len(TAGS)) for key in pool} if named else {}, {}
    for name in names:
        keys = rng.sample(pool, 2)
        values = {key: rng.randint(2, 60) for key in keys}
        first = rng.choice(FIRST)
        written = dict(values)  # named, half the defaults are constants defined at the top of the module
        for key in keys if named else []:
            if rng.random() < 0.5:
                written[key] = f"{key.upper()}_{tags[key].pop()}"
                constants[written[key]] = values[key]
        # The body passes one of them on with another value: a value passed is not the default.
        source.append(f"def {name}({first}, {', '.join(f'{key}={v}' for key, v in written.items())}):\n"
                      f"    result = {rng.choice(HELPERS)}({first}, {keys[0]}={rng.randint(2, 60)})\n"
                      f"    return {rng.choice(HELPERS)}(result, {keys[1]}={keys[1]})")
        defaults.append(values)
    if named:  # and two constants that no function uses
        constants |= {f"{key.upper()}_{tags[key].pop()}": rng.randint(2, 60) for key in rng.sample(pool, 2)}
        source[0] += "\n\n" + "\n".join(f"{c} = {v}" for c, v in rng.sample(sorted(constants.items()), len(constants)))
    key = rng.choice([key for key in pool if sum(key in d for d in defaults) >= min(2, k)])
    if total:
        answer = sum(d[key] for d in defaults if key in d)
        question = f"In `{path}`, add up the default values of the parameter `{key}` over all the functions that have that parameter. What is the sum?"
    else:
        name = rng.choice([n for n, d in zip(names, defaults) if key in d])
        answer = defaults[names.index(name)][key]
        question = f"In `{path}`, what is the default value of the parameter `{key}` of the function `{name}`?"
    return made(f"{question} {ASK}", {path: "\n\n\n".join(source) + "\n"}, "answer", answer, [("read_file", {"path": path}), f"Answer: {answer}"])


def output(rng, level):
    """Say what a small program prints, after reading it through a tool. The program is lab/tasks.py's."""
    t = program(rng, level)
    code = t["question"].split("\n\n", 1)[1].rsplit("\nReply with", 1)[0] + "\n"
    path = f"scripts/{rng.choice(VERBS)}_{rng.choice(NOUNS)}.py"
    return made(f"What does `python {path}` print? {ASK}", {path: code}, "answer", t["answer"], [("read_file", {"path": path}), f"Answer: {t['answer']}"])


SHAPES = [("total = 0", "total += item", "return total"), ("count = 0", "count += 1", "return count"), ("kept = []", "kept.append(item)", "return kept")]
OPS = ["<", "<=", ">", ">="]


def fix(rng, level):
    """Fix a described bug with one exact replacement. Other functions have the buggy line word for word."""
    k, same = [(2, 0), (3, 1), (4, 1), (5, 2), (7, 3), (9, 4)][level - 1]
    path, names = paths(rng, 1)[0], functions(rng, k)
    right, wrong = rng.sample(OPS, 2)

    def source(name, shape, op):
        start, step, end = SHAPES[shape]
        return f"def {name}(items, limit):\n    {start}\n    for item in items:\n        if item {op} limit:\n            {step}\n    {end}"

    # names[0] has the bug; names[1 : 1 + same] have its line and its shape, so that the line alone does not say where the edit goes.
    ops = [wrong] * (1 + same) + [rng.choice([o for o in OPS if o != wrong]) for _ in range(k - 1 - same)]
    shapes = [rng.randrange(len(SHAPES))] * (1 + same) + [rng.randrange(len(SHAPES)) for _ in range(k - 1 - same)]
    order = rng.sample(range(k), k)
    text = lambda good: "\n\n\n".join(source(names[i], shapes[i], right if good and i == 0 else ops[i]) for i in order) + "\n"
    request = (f"In `{path}`, the function `{names[0]}` has a bug: its line `if item {wrong} limit:` should be `if item {right} limit:`. "
               "Fix it with edit_file, and change nothing else.")
    old = source(names[0], shapes[0], wrong).split("\n            ")[0]  # from the def line to the buggy line
    edit = {"path": path, "old": old, "new": old.replace(f"item {wrong} limit", f"item {right} limit")}
    return made(request, {path: text(False)}, "files", {path: text(True)}, [("read_file", {"path": path}), ("edit_file", edit), "Fixed."])


CONSTANTS = "MAX_RETRIES TIMEOUT BATCH_SIZE PAGE_SIZE CACHE_TTL MAX_WORKERS BUFFER_SIZE QUEUE_LIMIT".split()


def locate(rng, level):
    """Find where a constant is defined, among files that use it and files with names like it, and change it there."""
    n, users, near, same_file = [(3, 1, 0, False), (5, 2, 1, False), (8, 3, 2, False), (8, 3, 2, True), (12, 4, 3, True)][level - 1]
    name = rng.choice(CONSTANTS)
    old, new = rng.sample(range(2, 100), 2)
    where, fns = paths(rng, n), functions(rng, n)
    others = [c for c in CONSTANTS if c != name]
    look_alike = rng.sample([f"{p}_{name}" for p in ("DEFAULT", "MIN", "OLD", "BASE")], near + same_file)  # with the same value
    files = {}
    for i, (path, fn) in enumerate(zip(where, fns)):
        a, b = rng.sample(others, 2)
        lines = [f'"""{path.split("/")[1][:-3].capitalize()} of the {path.split("/")[0]} package."""', ""]
        if i == 0:  # where it is defined
            lines += [f"{a} = {rng.randint(2, 99)}"] + ([f"{look_alike[-1]} = {old}"] if same_file else []) + [f"{name} = {old}", f"{b} = {rng.randint(2, 99)}", "", "",
                      f"def {fn}(items):", f"    return items[:{name}]"]
        elif i <= users:  # where it is used
            lines += [f"from {module(where[0])} import {name}", "", "", f"def {fn}(items):", f"    return {rng.choice(HELPERS)}(items, {name.lower()}={name})"]
        elif i <= users + near:  # a name like it, with its value
            lines += [f"{look_alike[i - users - 1]} = {old}", f"{a} = {rng.randint(2, 99)}", "", "", f"def {fn}(items):", f"    return items[:{a}]"]
        else:
            lines += [f"{a} = {rng.randint(2, 99)}", "", "", f"def {fn}(items):", f"    return {rng.choice(HELPERS)}(items, {a.lower()}={a})"]
        files[path] = "\n".join(lines) + "\n"
    defined = files[where[0]].split("\n")
    line = defined.index(f"{name} = {old}")
    old_text = "\n".join(defined[line - 1: line + 1]) if same_file else f"{name} = {old}"  # with the line before, when a look-alike makes it occur twice
    want = dict(files) | {where[0]: files[where[0]].replace(old_text, old_text.replace(f"\n{name} = {old}", f"\n{name} = {new}") if same_file else f"{name} = {new}")}
    request = (f"The constant `{name}` is defined in one of the project's files and used in others. "
               f"Change its value from {old} to {new} where it is defined, and change nothing else.")
    edit = {"path": where[0], "old": old_text, "new": want[where[0]].split("\n")[line - 1] + f"\n{name} = {new}" if same_file else f"{name} = {new}"}
    return made(request, files, "files", want, [("search", {"text": f"{name} = "}), ("edit_file", edit), "Done."])


def chain(rng, level):
    """What main() returns, when it calls a function in another module, which calls one in another, and so on."""
    k, extra, twins, branch = [(1, 1, False, False), (2, 1, False, False), (3, 1, False, False), (3, 2, True, False), (4, 2, True, False),
                               (5, 2, True, False), (4, 2, True, True), (5, 2, True, True)][level - 1]
    where, names = paths(rng, k + (k - 1) * branch), functions(rng, k * (1 + extra) + (k - 1) * branch)
    leaves, ends = where[k:], names[k * (1 + extra):]  # branching, function i also calls ends[i] from leaves[i], when x is on the other side of a bound
    x = value = rng.randint(2, 9)
    files = {"app.py": f"from {module(where[0])} import {names[0]}\n\n\ndef main():\n    return {names[0]}({x})\n"}

    def body(op, c, then=None):
        return f"{then}(x {op} {c})" if then else f"x {op} {c}"

    for i, path in enumerate(where[:k]):
        op, c = rng.choice([("+", rng.randint(2, 20)), ("-", rng.randint(2, 9)), ("*", rng.randint(2, 3))])
        before, value = value, value + c if op == "+" else value - c if op == "-" else value * c
        then = names[i + 1] if i + 1 < k else None
        funcs = [f"def {names[i]}(x):\n    return {body(op, c, then)}"]
        imports = f"from {module(where[i + 1])} import {then}\n" if then else ""
        if branch and then:
            above = rng.random() < 0.5  # whether x is above the bound, where the chain goes on
            bound = before - rng.randint(1, 5) if above else before + rng.randint(0, 5)
            go, off = f"return {body(op, c, then)}", f"return {body(rng.choice('+-'), rng.randint(2, 20), ends[i])}"
            funcs = [f"def {names[i]}(x):\n    if x > {bound}:\n        {go if above else off}\n    {off if above else go}"]
            imports += f"from {module(leaves[i])} import {ends[i]}\n"
            files[leaves[i]] = f"def {ends[i]}(x):\n    return {body(rng.choice('+-'), rng.randint(2, 20))}\n"
        funcs += [f"def {d}(x):\n    return {body(rng.choice('+-'), rng.randint(2, 20))}" for d in names[k + i * extra: k + (i + 1) * extra]]
        rng.shuffle(funcs)
        files[path] = (imports + "\n\n" if imports else "") + "\n\n\n".join(funcs) + "\n"
        if twins and then:  # a module of the same name in another package, with a function of the same name
            pkg, noun = where[i + 1].split("/")
            twin = f"{rng.choice([p for p in PACKAGES if f'{p}/{noun}' not in files and f'{p}/{noun}' not in where])}/{noun}"
            files[twin] = f"def {then}(x):\n    return {body(rng.choice('+-'), rng.randint(2, 20))}\n"
    request = f"What does the function `main` in `app.py` return? {ASK}"
    reads = [("read_file", {"path": p}) for p in ["app.py", *where[:k]]]
    return made(request, files, "answer", value, reads + [f"Answer: {value}"])


FAMILIES = {f.__name__: f for f in (issue, read, output, fix, locate, chain)}
LEVELS = {"issue": 10, "read": 10, "output": 10, "fix": 6, "locate": 5, "chain": 8}
# The yardstick. Chosen on gpt-oss-20b alone (seeds "dev" and "dev2", 4 tasks per level): per family, the hardest
# level at which it solved some but not all, the cheaper of two when the levels do not order the difficulty (fix).
# issue has no such level: gpt-oss-20b filed every issue right at levels 4 to 10 (28 of 28), so it is left out.
TEST = "read:9 output:8 fix:3 locate:4 chain:7".split()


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


# Talking to the server.


def body(messages, first):
    """A request as an agent sends it; at a task's start, the server is asked to start from a clean state."""
    b = {"messages": messages, "tools": TOOLS, "temperature": 0, "max_tokens": LIMIT, "reasoning_effort": EFFORT, "keyhole_date": DATE}
    return b | ({"keyhole_restart": True} if first else {})


def send(b, deadline):
    """(status, decoded reply, seconds) of one request; TimeoutError past the deadline."""
    left = deadline - time.time()
    if left <= 0:
        raise TimeoutError
    t0 = time.time()
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=left)
    try:
        conn.request("POST", "/v1/chat/completions", body=json.dumps(b).encode(), headers={"Content-Type": "application/json"})
        r = conn.getresponse()
        text = r.read().decode()
    finally:
        conn.close()
    return r.status, json.loads(text), time.time() - t0


def judge(task, state, content):
    if task["kind"] == "files":
        return "solved" if state["files"] == task["want"] else "wrong"
    if task["kind"] == "issues":
        key = lambda it: json.dumps(it, sort_keys=True)
        return "solved" if sorted(map(key, state["issues"])) == sorted(map(key, task["want"])) else "wrong"
    said = re.findall(r"answer\W{0,3}:(.*)", content, re.I)  # the number on the last "Answer:" line, as lab/tasks.py reads it
    got = re.findall(r"-?\d{1,3}(?:,\d{3})+(?!\d)|-?\d+", said[-1]) if said else []
    if not got:
        return "no answer"
    return "solved" if int(got[-1].replace(",", "")) == task["want"] else "wrong"


def attempt(task, deadline, send=send):
    """Plays one task through the server. Returns its record: verdict, requests, the conversation, the end state."""
    state = {"files": dict(task["files"]), "issues": []}
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task["request"]}]
    requests, verdict = [], "too many steps"
    for step in range(task["steps"]):
        status, reply, seconds = send(body(messages, step == 0), deadline)
        if status != 200:
            verdict = "too long" if reply.get("error", {}).get("code") == "context_length_exceeded" else "refused"
            requests.append({"status": status, "error": reply.get("error"), "seconds": round(seconds, 2)})
            break
        choice, usage = reply["choices"][0], reply["usage"]
        message, finish = choice["message"], choice["finish_reason"]
        requests.append({"id": reply["id"], "finish": finish, "prompt": usage["prompt_tokens"], "kept": usage["prompt_tokens_details"]["cached_tokens"],
                         "written": usage["completion_tokens"], "seconds": round(seconds, 2)})
        messages.append(message)  # sent back as it came, with its reasoning: the conversation grows by appending
        if finish == "length":
            verdict = "cut off"
            break
        calls = message.get("tool_calls") or []
        if not calls:
            verdict = judge(task, state, message.get("content") or "")
            break
        f = calls[0]["function"]  # the server ends a reply at its first call
        if f["name"] not in RUN:
            verdict = "no such tool"
            break
        try:
            args = json.loads(f["arguments"])
        except ValueError:
            args = None
        if not isinstance(args, dict):
            verdict = "bad json"
            break
        messages.append({"role": "tool", "tool_call_id": calls[0]["id"], "content": RUN[f["name"]](state, args)})
    else:  # out of steps: files or issues already right count, an answer not given does not
        if task["kind"] != "answer" and judge(task, state, "") == "solved":
            verdict = "solved"
    changed = {p: t for p, t in state["files"].items() if task["files"].get(p) != t}
    return {"verdict": verdict, "requests": requests, "messages": messages[1:], "changed": changed, "issues": state["issues"]}


LOG = re.compile(r"(chatcmpl-\d+): \d+ prompt tokens, \d+ kept, \d+ run in ([\d.]+) s .*? written in ([\d.]+) s.*?(?:restarted first, (\d+) experts read back in ([\d.]+) s)?$")


def records(path):
    """The records of OUT.jsonl, by task; the first if a task has several."""
    out = {}
    if Path(path).exists():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            out.setdefault(r["task"], r)
    return out


def job(engine, model, warm, tasks_path, out_path, seconds, *flags):
    """Starts the server, does the tasks not yet in OUT.jsonl in order while they can end within SECONDS of
    the start, and stops the server. A task cut by the time is not saved: the next job does it again."""
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    start = time.time()
    deadline = start + float(seconds)
    tasks = json.loads(Path(tasks_path).read_text())
    have = records(out_path)
    todo = [i for i in range(len(tasks)) if i not in have]
    log = []
    proc = subprocess.Popen([os.path.abspath(engine), "serve", model, warm, "--port", str(PORT), *flags],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
    threading.Thread(target=lambda: log.extend(proc.stdout), daemon=True).start()
    done, longest = 0, 0.0
    try:
        while True:  # the port is bound before the model loads: the answer comes once it has
            assert proc.poll() is None and time.time() < deadline, "the server did not come up:\n" + "".join(log)
            try:
                conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=deadline - time.time())
                conn.request("GET", "/v1/models")
                served = json.loads(conn.getresponse().read())["data"][0]["id"]
                break
            except OSError:
                time.sleep(0.3)
        assert proc.poll() is None and served == Path(model).stem, f"another server answers on port {PORT}: {served}"
        print(f"server up after {time.time() - start:.1f} s; {len(todo)} of {len(tasks)} tasks to do")
        for i in todo:
            if done and time.time() + longest > deadline:
                print(f"stopped before task {i}: it might take {longest:.0f} s, past {seconds} s")
                break
            t0 = time.time()
            try:
                r = attempt(tasks[i], deadline)
            except (TimeoutError, OSError) as e:
                print(f"stopped in task {i} ({type(e).__name__}), past {seconds} s or the server gone: it is not saved")
                break
            ids = {q["id"] for q in r["requests"] if "id" in q}
            for _ in range(20):  # the server writes a request's log line just before its reply
                seen = {m.group(1): m.groups()[1:] for line in list(log) if (m := LOG.search(line.strip()))}
                if ids <= set(seen):
                    break
                time.sleep(0.05)
            for q in r["requests"]:
                if q.get("id") in seen:
                    prompt_s, reply_s, experts, restart_s = seen[q["id"]]
                    q |= {"prompt_s": float(prompt_s), "reply_s": float(reply_s)} | ({"restart_s": float(restart_s), "restored": int(experts)} if restart_s else {})
            r = {"task": i, "family": tasks[i]["family"], "level": tasks[i]["level"], "seconds": round(time.time() - t0, 2)} | r
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(r) + "\n")
            longest, done = max(longest, time.time() - t0), done + 1
            q = r["requests"]
            print(f"task {i} {r['family']}:{r['level']}: {r['verdict']}; {len(q)} requests, {sum(x.get('prompt', 0) - x.get('kept', 0) for x in q)} prompt tokens run, "
                  f"{sum(x.get('kept', 0) for x in q)} kept, {sum(x.get('written', 0) for x in q)} written; {r['seconds']:.1f} s")
    finally:
        proc.terminate()
        proc.wait()
        with open(out_path + ".server.log", "a", encoding="utf-8") as f:
            f.write("".join(log))
    print(f"{done} tasks done in {time.time() - start:.1f} s; the server is stopped (exit {proc.returncode}); {len(todo) - done} left")


def left(tasks_path, out_path):
    print(len(json.loads(Path(tasks_path).read_text())) - len(records(out_path)))


# Scoring.


def table(runs):
    """Per run: per family and level and over all, solved with its interval, the other verdicts, and the cost."""
    for name, rs in runs.items():
        if not rs:
            print(f"\n{name}: no tasks done")
            continue
        groups = {}
        for i, r in rs.items():
            groups.setdefault(f"{r['family']}:{r['level']}", []).append(i)
        groups["all"] = sorted(rs)
        print(f"\n{name}: {len(rs)} tasks\n{'family:level':14} {'tasks':>5} {'solved':>7} {'95% interval':>14}  {'per task: requests, prompt run, kept, written, seconds':>55}  other verdicts")
        for g, ids in sorted(groups.items(), key=lambda kv: (kv[0] == "all", kv[0])):
            v = [rs[i]["verdict"] for i in ids]
            lo, hi = wilson(v.count("solved"), len(v))
            q = [x for i in ids for x in rs[i]["requests"]]
            mean = lambda f: sum(map(f, q)) / len(ids)
            cost = f"{len(q) / len(ids):.1f} {mean(lambda x: x.get('prompt', 0) - x.get('kept', 0)):11.0f} {mean(lambda x: x.get('kept', 0)):6.0f} {mean(lambda x: x.get('written', 0)):8.0f} {sum(rs[i]['seconds'] for i in ids) / len(ids):8.1f}"
            other = ", ".join(f"{k} {v.count(k)}" for k in VERDICTS[1:] if k in v)
            print(f"{g:14} {len(v):5} {v.count('solved') / len(v):7.0%} {f'{lo:.0%} to {hi:.0%}':>14}  {cost:>55}  {other}")


def score(tasks_path, *runs):
    tasks = json.loads(Path(tasks_path).read_text())
    runs = {name: records(path) for name, path in (r.split("=", 1) for r in runs)}
    common = sorted(set.intersection(*(set(rs) for rs in runs.values())))
    print(f"{len(tasks)} tasks in {tasks_path}; {len(common)} done by every run")
    table(runs)
    names = list(runs) if common else []
    for x in range(len(names)):
        for y in range(x + 1, len(names)):
            a, b = names[x], names[y]
            sa = {i: runs[a][i]["verdict"] == "solved" for i in common}
            sb = {i: runs[b][i]["verdict"] == "solved" for i in common}
            only_a, only_b = sum(sa[i] and not sb[i] for i in common), sum(sb[i] and not sa[i] for i in common)
            both, n = sum(sa[i] and sb[i] for i in common), len(common)
            d = (only_b - only_a) / n
            half = Z * math.sqrt(only_a + only_b - (only_b - only_a) ** 2 / n) / n
            print(f"\n{b} against {a}, the same {n} tasks: both {both}, only {a} {only_a}, only {b} {only_b}, neither {n - both - only_a - only_b}")
            print(f"difference {d:+.1%} (95% interval {d - half:+.1%} to {d + half:+.1%}), McNemar exact p = {mcnemar(only_a, only_b):.2g}")
            for p, o in ((a, b), (b, a)):
                print(f"only {p}: " + ", ".join(f"{i} {tasks[i]['family']} ({runs[o][i]['verdict']})" for i in common if runs[p][i]["verdict"] == "solved" != runs[o][i]["verdict"]))
            print(f"conversations that differ in any message: {sum(bare(runs[a][i]['messages']) != bare(runs[b][i]['messages']) for i in common)} of {n}")


def bare(messages):
    """A conversation without the server's call ids: they count its requests since it started, and the model never sees them."""
    strip = lambda d, key: {k: v for k, v in d.items() if k != key}
    return [strip(m, "tool_call_id") | ({"tool_calls": [strip(c, "id") for c in m["tool_calls"]]} if m.get("tool_calls") else {}) for m in messages]


def cost(out_path, faster="5"):
    """What a run took per task, from its records and the server's own timings, and what the whole test set
    (TEST, 12 tasks per family) would take at the same per-family means: today, and with prompts run
    FASTER times as fast. A job spends its first seconds loading the model (the log's "server up" lines)
    and gives up about one task's time at its end; rig time = task time + jobs * load, jobs = task time /
    (165 - load - one task)."""
    rs, faster = records(out_path), float(faster)
    q = lambda r, key: sum(x.get(key, 0) for x in r["requests"])
    print(f"{'task':>4} {'family:level':14} {'verdict':15} {'requests':>8} {'prompt run':>10} {'kept':>6} {'written':>7} {'prompt s':>8} {'reply s':>7} {'restart s':>9} {'task s':>6}")
    for i, r in sorted(rs.items()):
        print(f"{i:4} {r['family'] + ':' + str(r['level']):14} {r['verdict']:15} {len(r['requests']):8} {q(r, 'prompt') - q(r, 'kept'):10} {q(r, 'kept'):6} {q(r, 'written'):7} "
              f"{q(r, 'prompt_s'):8.1f} {q(r, 'reply_s'):7.1f} {q(r, 'restart_s'):9.1f} {r['seconds']:6.1f}")
    families = {}
    for r in rs.values():
        families.setdefault(r["family"], []).append(r)
    mean = lambda f: sum(f(r) for r in rs.values()) / len(rs)
    run, written = mean(lambda r: q(r, "prompt") - q(r, "kept")), mean(lambda r: q(r, "written"))
    ps, ws = mean(lambda r: q(r, "prompt_s")), mean(lambda r: q(r, "reply_s"))
    print(f"per task: {run:.0f} prompt tokens run in {ps:.1f} s ({run / ps:.1f} tok/s), {written:.0f} written in {ws:.1f} s ({written / ws:.1f} tok/s), "
          f"{mean(lambda r: q(r, 'restart_s')):.1f} s restarting, {mean(lambda r: r['seconds']):.1f} s in all")
    ups = [float(m.group(1)) for m in re.finditer(r"server up after ([\d.]+) s", Path(out_path + ".log").read_text(encoding="utf-8"))] if Path(out_path + ".log").exists() else []
    load = sum(ups) / len(ups) if ups else 0.0
    for label, f in (("today", 1.0), (f"prompts {faster:g} times as fast", faster)):
        per = {fam: sum(r["seconds"] - q(r, "prompt_s") * (1 - 1 / f) for r in g) / len(g) for fam, g in families.items()}
        one = sum(per.values()) / len(per)
        tasks = 12 * sum(per.get(spec.split(":")[0], one) for spec in TEST)  # a family not in the run at the mean of those that are
        jobs = math.ceil(tasks / (165 - load - one))
        print(f"the {12 * len(TEST)} test tasks, {label}: {tasks / 60:.0f} minutes of tasks, about {jobs} jobs of which {load:.0f} s each load the model: "
              f"{(tasks + jobs * load) / 60:.0f} minutes of rig" + ("" if len(per) == len(TEST) else f" (families in the run: {sorted(per)}; the others at their mean)"))


def show(tasks_path, out_path, family=None, verdict=None):
    sys.stdout.reconfigure(encoding="utf-8")
    tasks = json.loads(Path(tasks_path).read_text())
    for i, r in sorted(records(out_path).items()):
        t = tasks[i]
        if family not in (None, t["family"]) or verdict not in (None, r["verdict"]):
            continue
        print(f"=== task {i} {t['family']}:{t['level']}: {r['verdict']}, {len(r['requests'])} requests, {r['seconds']} s; want {t['want'] if t['kind'] != 'files' else 'the files below'}")
        for m in r["messages"]:
            for key in ("reasoning_content", "content"):
                if m.get(key):
                    print(f"--- {m['role']} {key}\n{m[key]}")
            for c in m.get("tool_calls") or []:
                print(f"--- call {c['function']['name']} {c['function']['arguments']}")
        if t["kind"] == "files":
            for p, want in t["want"].items():
                got = r["changed"].get(p, t["files"].get(p, ""))
                print(f"--- {p}: " + ("as wanted" if got == want else "differs from the wanted file:\n" + "".join(difflib.unified_diff(want.splitlines(True), got.splitlines(True), "wanted", "made"))))
        if t["kind"] == "issues":
            print(f"--- issues filed: {r['issues']}")
        print()


def wire(tasks_path, index):
    t = json.loads(Path(tasks_path).read_text())[int(index)]
    print(json.dumps(body([{"role": "system", "content": SYSTEM}, {"role": "user", "content": t["request"]}], True), indent=1))


def power(*sizes):
    """What the yardstick can show: the chance that the exact test finds a real difference d (p < 0.05) with n
    paired tasks, when a share psi of them is solved by one of the two runs only; and the tasks it needs for 80%."""
    for n in map(int, sizes or (60,)):
        print(f"{n} paired tasks: the chance to find a difference of")
        for d in (0.10, 0.20):
            print(f"  {d:.0%}: " + ", ".join(f"share {s:.2f}: {found(n, s, d):.0%}" for s in (0.10, 0.20, 0.30, 0.40) if s >= d))
    for d in (0.10, 0.20):
        print(f"tasks needed for 80% at a difference of {d:.0%} (Connor's formula; in brackets what the exact test finds with that many): "
              + ", ".join(f"share {s:.2f}: {needed(s, d)} ({found(needed(s, d), s, d):.0%})" for s in (0.15, 0.20, 0.30, 0.40) if s > d))


def check():
    """Every family's own solution solves every task it makes, through attempt() with a scripted server;
    the tools answer as documented; each way a task can end gets its verdict."""
    def server(script):
        """A stand-in for engine serve that replies with the script's steps in turn: a call (name, arguments text) or a last message."""
        def send(b, deadline):
            assert b["temperature"] == 0 and b["keyhole_date"] == DATE and ("keyhole_restart" in b) == (len(b["messages"]) == 2)
            step = script[sum(m["role"] == "assistant" for m in b["messages"])]
            if step == "length":
                return 200, {"id": "x", "choices": [{"message": {"role": "assistant", "content": "..."}, "finish_reason": "length"}], "usage": USAGE}, 0.0
            if isinstance(step, str):
                return 200, {"id": "x", "choices": [{"message": {"role": "assistant", "content": step}, "finish_reason": "stop"}], "usage": USAGE}, 0.0
            call = {"id": "c", "type": "function", "function": {"name": step[0], "arguments": step[1] if isinstance(step[1], str) else json.dumps(step[1])}}
            return 200, {"id": "x", "choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [call]}, "finish_reason": "tool_calls"}], "usage": USAGE}, 0.0
        return send

    USAGE = {"prompt_tokens": 1, "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": 0}}
    for family, f in FAMILIES.items():
        for level in range(1, LEVELS[family] + 1):
            for i in range(20):
                t = f(random.Random(f"check/{family}/{level}/{i}"), level)
                assert len(t["solution"]) <= t["steps"] and (t["kind"] != "files" or t["files"] != t["want"]), (family, level)
                r = attempt(t, math.inf, server(t["solution"]))
                assert r["verdict"] == "solved", (family, level, i, r["verdict"], r["messages"])
                if t["kind"] == "answer":
                    assert attempt(t, math.inf, server(t["solution"][:-1] + [f"Answer: {t['want'] + 1}"]))["verdict"] == "wrong"
    t = FAMILIES["fix"](random.Random("check"), 5)
    path, = t["files"]
    line = t["solution"][1][1]["old"].split("\n")[-1].strip()
    assert t["files"][path].count(line) == 4 and t["files"][path].count(t["solution"][1][1]["old"]) == 1  # the line alone occurs 1 + 3 times
    state = {"files": dict(t["files"]), "issues": []}
    assert edit_file(state, {"path": path, "old": line, "new": "x"}).startswith("error: old occurs 4 times") and state["files"] == t["files"]
    assert edit_file(state, {"path": "./" + path, "old": "nowhere", "new": "x"}) == f"error: old occurs 0 times in {path}"
    assert read_file(state, {"path": "/" + path}) == t["files"][path] and read_file(state, {}).startswith("error")
    assert list_files(state, {}) == path and list_files(state, {"dir": path.split("/")[0] + "/"}) == path and list_files(state, {"dir": "none"}).startswith("no files")
    assert search(state, {"text": line}).count("\n") == 3 and create_issue(state, {"title": "x", "priority": "urgent"}).startswith("error")
    assert attempt(t, math.inf, server(t["solution"][:2] + [("list_files", {})] * t["steps"]))["verdict"] == "solved"  # right, then out of steps
    assert attempt(t, math.inf, server([("list_files", {})] * t["steps"]))["verdict"] == "too many steps"
    t = FAMILIES["read"](random.Random("check"), 2)
    ends = {"bad json": [("read_file", '{"path": ')], "no such tool": [("repo_browser.open_file", {"path": "x"})], "cut off": ["length"],
            "too many steps": [("list_files", {})] * t["steps"], "no answer": ["It is 7."], "wrong": [f"Answer: {t['want'] + 1}"], "solved": [f"**Answer:** {t['want']}"]}
    for want, script in ends.items():
        assert attempt(t, math.inf, server(script))["verdict"] == want, want
    t = FAMILIES["issue"](random.Random("check"), 6)
    assert attempt(t, math.inf, server(t["solution"][-2::-1] + ["Done."]))["verdict"] == "solved"  # in the other order
    assert attempt(t, math.inf, server(t["solution"][:1] + ["Done."]))["verdict"] == "wrong"
    call = lambda i: [{"role": "assistant", "tool_calls": [{"id": f"call_{i}_0", "function": {"name": "x"}}]}, {"role": "tool", "tool_call_id": f"call_{i}_0", "content": "r"}]
    assert bare(call(1)) == bare(call(8)) and call(1) != call(8)
    print("self-check passed")


if __name__ == "__main__":
    commands = {"make": make, "job": job, "left": left, "score": score, "cost": cost, "show": show, "wire": wire, "power": power, "check": check}
    commands[sys.argv[1]](*sys.argv[2:])
