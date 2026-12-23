"""`engine lite serve` held to its own exact path: python -I lab/liteserve_check.py ENGINE MODEL.gguf [server flags...]

A conversation of four requests is sent to one server (each request reusing what the last one left: GLM's cache cut
back, NemoChonk's state taken back), streamed and not, with drafts and without; every reply's text, thinking and tool
calls must be the same as a fresh server's answer to that request alone, with no drafts. Prints the timings the server
measured. Exits 1 on any difference.
"""
import json
import socket
import subprocess
import sys
import time
import urllib.request


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class Server:
    def __init__(self, engine, model, flags):
        self.port = free_port()
        import tempfile
        self.log = tempfile.TemporaryFile(mode="w+")
        self.p = subprocess.Popen([engine, "lite", "serve", model, "--port", str(self.port)] + flags, stderr=self.log, text=True)
        for _ in range(600):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=1).read()
                return
            except OSError:
                time.sleep(0.5)
        raise SystemExit("the server did not start")

    def ask(self, body):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        data = urllib.request.urlopen(req, timeout=3600).read().decode()
        if not body.get("stream"):
            r = json.loads(data)
            m = r["choices"][0]["message"]
            return {"content": m.get("content", ""), "reasoning": m.get("reasoning_content", ""), "calls": m.get("tool_calls", []), "finish": r["choices"][0]["finish_reason"], "timings": r["timings"]}
        out = {"content": "", "reasoning": "", "calls": [], "finish": None, "timings": None}
        for line in data.split("\n"):
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            c = json.loads(line[6:])
            d = c["choices"][0]["delta"]
            out["content"] += d.get("content") or ""
            out["reasoning"] += d.get("reasoning_content") or ""
            out["calls"] += d.get("tool_calls", [])
            out["finish"] = c["choices"][0]["finish_reason"] or out["finish"]
            out["timings"] = c.get("timings") or out["timings"]
        return out

    def close(self):
        self.p.terminate()
        self.p.wait()
        self.log.seek(0)
        return self.log.read()


def main(engine, model, *flags):
    flags = list(flags)
    n = 48
    talk = [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Count from one to twenty, then say it again."}]
    bodies = []
    for turn in range(4):
        bodies.append({"messages": [dict(m) for m in talk], "max_tokens": n, "stream": turn % 2 == 1})
        talk.append({"role": "assistant", "content": f"reply {turn}"})
        talk.append({"role": "user", "content": f"And once more, turn {turn + 2}."})
    bad = 0
    for drafts in ("0", "8"):
        s = Server(engine, model, flags + ["--drafts", drafts])
        got = [s.ask(b) for b in bodies]
        for line in s.close().splitlines():
            if "experts" in line:
                print("  server:", line)
        for i, (b, g) in enumerate(zip(bodies, got)):
            fresh = Server(engine, model, flags + ["--drafts", "0"])
            want = fresh.ask(dict(b, stream=False))
            fresh.close()
            same = all(g[k] == want[k] for k in ("content", "reasoning", "finish")) and [c["function"] for c in g["calls"]] == [c["function"] for c in want["calls"]]
            bad += not same
            t = g["timings"]
            print(f"drafts {drafts}, request {i} ({'streamed' if b['stream'] else 'whole'}): {'the same as a fresh server' if same else 'DIFFERENT from a fresh server'}; "
                  f"{t['cache_n']} positions kept, {t['prompt_n']} run, {t['predicted_n']} written in {t['passes']} passes ({t['kept']} of {t['drafted']} drafts kept), {t['seconds']} s")
    print("all replies the same" if bad == 0 else f"{bad} replies differ")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main(*sys.argv[1:])
