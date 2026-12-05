"""One session of Claude Code against the recorder, for finding when it compacts: no model, no rig.

    python lab/window.py files WORK 200 600             (test files f001.txt ..., about 800 tokens each, and WORK/summary.md)
    python lab/window.py share NAME [K]                 (what the engine would keep and run again at the first K compactions of a run)
    python lab/window.py NAME --dir WORK --summary WORK/summary.md [--window N] [--output-room] [--seconds 300]
                         [--port 8091] [--per-message N] [--cut-at N] [--all] [--env KEY=VALUE ...] [-- more arguments of claude]

Starts `lab/client.py record` into results/cache/client/NAME (of the main checkout) with `--reads WORK`
(the files of WORK, one more at each reply), runs Claude Code in WORK as `code.sh` does (`--bare`, `-p`,
`--no-session-persistence`, the Read tool only) with the given environment, stops the recorder, and prints
every request: its tokens (the model's own count), what the recorder answered, and the line the client printed.
`files` makes what the runs read: N files of W random words each (seeded by the file's number, so the same everywhere),
and the summary the recorder answers with (447 tokens). WORK holds only files made for this and is the client's working directory. The model's file is the main checkout's.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAIN = Path(subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=HERE, capture_output=True, text=True).stdout.strip()).parent


def flag(argv, name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


VOCAB = ("the of and to in a is that for it as was with be by on not he this are or his from at which but have an had "
         "they you were their one all we can her has there been if more when will would who so no she other its may "
         "these two like him into time has look more write go see number way could people my than first water been "
         "call who oil its now find long down day did get come made may part over new sound take only little work know "
         "place year live me back give most very after thing our just name good sentence man think say great where help "
         "through much before line right too mean old any same tell boy follow came want show also around form three "
         "small set put end does another well large must big even such because turn here why ask went men read need "
         "land different home us move try kind hand picture again change off play spell air away animal house point "
         "page letter mother answer found study still learn should world high every near add food between own below "
         "country plant last school father keep tree never start city earth eyes light thought head under story saw "
         "left don't few while along might close something seem next hard open example begin life always those both "
         "paper together got group often run important until children side feet car mile night walk white sea began "
         "grow took river four carry state once book hear stop without second later miss idea enough eat face watch far").split()


def files(work, n, words):
    import random
    work.mkdir(parents=True, exist_ok=True)
    for k in range(1, n + 1):
        w = random.Random(k)
        text = [w.choice(VOCAB) for _ in range(words)]
        (work / f"f{k:03}.txt").write_text(f"File {k}.\n" + "\n".join(" ".join(text[i:i + 12]) for i in range(0, words, 12)) + "\n", encoding="utf-8")
    last = (work / f"f{max(n - 1, 1):03}.txt").read_text()[:2000]
    (work / "summary.md").write_text(f"<analysis>\nThe user asked to read a row of files one by one; they were read in order.\n</analysis>\n<summary>\n{last}\n</summary>\n")


def share(name, k):
    """For the first k compactions: the tokens each request shares with the one before it, as `engine serve` keeps them
    (the first system block, whose billing header changes with every conversation's first message, is left out)."""
    os.environ.setdefault("KEYHOLE_ENGINE", str(MAIN / "engine/target/release/keyhole-engine.exe"))
    sys.path.insert(0, str(HERE))
    import client
    model = str(MAIN / "models/gpt-oss-120b-GGUF/gpt-oss-120b-MXFP4.gguf")
    recs = []
    for f in sorted((MAIN / "results/cache/client" / name).glob("[0-9]*.json")):
        r = json.loads(f.read_bytes())
        if r["path"].split("?")[0] == "/v1/messages" and isinstance(r["body"], dict) and not str(r["answer"]).startswith(("prompt is too long", "input length")):
            r["body"] = dict(r["body"], system=client.parts(r["body"].get("system"))[1:])
            recs.append((f.stem, r))

    def kept(a, b):
        ta, tb = client.text_of(a), client.text_of(b)
        i = next((i for i, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb)))
        return client.count_tokens(model, ta[:i])

    for j, (n, r) in enumerate(recs):
        if r["answer"] == "summary" and k > 0 and 0 < j < len(recs) - 1:
            k -= 1
            (m, prev), (o, after) = recs[j - 1], recs[j + 1]
            a, b = kept(prev["body"], r["body"]), kept(r["body"], after["body"])
            print(f"compaction {n}: summary request {r['tokens']} tokens, {a} kept from request {m}, {r['tokens'] - a} run; "
                  f"request after it ({o}) {after['tokens']} tokens, {b} kept, {after['tokens'] - b} run")


def main(argv):
    if argv[0] == "share":
        return share(argv[1], int(argv[2]) if len(argv) > 2 else 2)
    if argv[0] == "files":
        return files(Path(argv[1]), int(argv[2]), int(argv[3]))
    name, rest = argv[0], argv[1:]
    extra = rest[rest.index("--") + 1:] if "--" in rest else []
    rest = rest[:rest.index("--")] if "--" in rest else rest
    out = MAIN / "results/cache/client" / name
    port = int(flag(rest, "--port", 8091))
    assert not out.exists(), f"{out} exists: every run gets a folder of its own"
    work = Path(flag(rest, "--dir")).resolve()
    env = dict(os.environ, ANTHROPIC_BASE_URL=f"http://127.0.0.1:{port}", ANTHROPIC_API_KEY="local", CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1")
    env.update(a.split("=", 1) for i, a in enumerate(rest) if rest[i - 1] == "--env")
    record = [sys.executable, str(HERE / "client.py"), "record", str(out), "--port", str(port), "--reads", str(work), "--summary", flag(rest, "--summary"),
              "--tokenizer", str(MAIN / "models/gpt-oss-120b-GGUF/gpt-oss-120b-MXFP4.gguf")]
    record += ["--window", flag(rest, "--window")] if "--window" in rest else []
    record += ["--output-room"] if "--output-room" in rest else []
    record += ["--per-message", flag(rest, "--per-message")] if "--per-message" in rest else []
    record += ["--cut-at", flag(rest, "--cut-at")] if "--cut-at" in rest else []
    out.mkdir(parents=True)
    server = subprocess.Popen(record, env=dict(os.environ, KEYHOLE_ENGINE=str(MAIN / "engine/target/release/keyhole-engine.exe")), stdout=(out / "recorder.log").open("w"), stderr=subprocess.STDOUT, text=True)
    time.sleep(2)
    prompt = "Read the files f001.txt, f002.txt, f003.txt and so on in this directory, one after another, and say ok when you have read them all."
    claude = [shutil.which("claude"), "--bare", "--model", "keyhole", "-p", prompt, "--no-session-persistence", "--tools", "Read", "--debug-file", str(out / "claude-debug.log"), *extra]
    began = time.time()
    try:
        done = subprocess.run(claude, cwd=work, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=int(flag(rest, "--seconds", 300)))
        print(f"claude ended with {done.returncode} after {time.time() - began:.0f} s; it printed: {done.stdout.strip()[:300]!r} {done.stderr.strip()[:300]!r}")
    except subprocess.TimeoutExpired:
        print("claude was stopped at the time limit")
    server.kill()
    report(out, "--all" in rest)


def report(out, every=False):
    """What the recording shows: the last ordinary request before each summary request, the summary request, the request after it."""
    rows = []
    for f in sorted(out.glob("[0-9]*.json")):
        r = json.loads(f.read_bytes())
        if r["path"].split("?")[0] != "/v1/messages" or not isinstance(r["body"], dict):
            continue
        answer = str(r["answer"])
        kind = "summary" if answer == "summary" else "cut" if answer == "cut" else "refused" if "too long" in answer or "exceed" in answer else "ok" if answer == "ok" else "read"
        rows.append((int(f.stem), kind, r.get("tokens"), len(r["body"].get("messages", [])), r["body"].get("max_tokens"), answer))
        if every:
            print(f.stem, kind, r.get("tokens"), "tokens,", rows[-1][3], "messages, max_tokens", rows[-1][4], answer[-50:])
    reads = [x for x in rows if x[1] == "read"]
    print(f"{len(rows)} requests, {len(reads)} reads, {sum(x[1] == 'refused' for x in rows)} refused, the largest request answered {max([x[2] for x in rows if x[1] != 'refused'] or [0])} tokens, max_tokens sent {sorted({x[4] for x in rows})}")
    for i, x in enumerate(rows):
        if x[1] != "summary":
            continue
        before = next((y for y in reversed(rows[:i]) if y[1] == "read"), None)
        refused = i > 0 and rows[i - 1][1] == "refused"
        after = next((y for y in rows[i + 1:] if y[1] in ("read", "ok")), None)
        print(f"  compaction at request {x[0]}: last ordinary request {before and before[2]} tokens ({before and before[3]} messages), "
              f"{'after a refusal of ' + str(rows[i - 1][2]) + ', ' if refused else ''}summary request {x[2]} tokens ({x[3]} messages, max_tokens {x[4]}), request after it {after and after[2]} tokens ({after and after[3]} messages)")


if __name__ == "__main__":
    main(sys.argv[1:])
