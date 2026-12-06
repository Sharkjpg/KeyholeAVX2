"""A served session's passes and reads, from the engine's log (KEYHOLE_TURNS and KEYHOLE_TIMES set).

    python -I lab/logpasses.py LOG [LOG...]

Reads counts and milliseconds only, as `logparts.py` does; nothing of what was said is read, and no line of
the log is printed as it is. Three kinds of line:

- "N passes that checked K positions wrote T tokens a pass in M ms" (KEYHOLE_TIMES): counted from the load, so
  the last one of each K is the session's;
- "... P passes, D drafts made, E kept; of them C copied from the context, F kept" and "... began in thinking A
  in B passes, in answers ..., in calls ..." (KEYHOLE_TURNS): a reply's own, summed;
- each request's line, "msg_N: P prompt tokens, K kept, R run in S s ...; W written in T s".

Prints, for each log: the passes by the positions they checked (how many, the tokens they wrote, their share
of the writing time, ms a pass and a token), the drafts made and kept, the tokens a pass by the kind of text,
and the reads by the tokens a request ran (requests, tokens, seconds, their share of the reading, tok/s).
What it is for: a pass's first position costs four of its further ones, so a session's writing time is
mostly its passes' fixed cost, and its reading time is mostly its long reads.
"""
import re
import sys

PASS = re.compile(r"(\d+) passes that checked (\d+) positions wrote ([\d.]+) tokens a pass in ([\d.]+) ms")
DRAFTS = re.compile(r"(\d+) passes, (\d+) drafts made, (\d+) kept; of them (\d+) copied from the context, (\d+) kept")
KINDS = re.compile(r"began in thinking (\d+) in (\d+) passes, in answers (\d+) in (\d+) passes, in calls (\d+) in (\d+) passes")
REQUEST = re.compile(r"msg_\d+: (\d+) prompt tokens, (\d+) kept, (\d+) run in ([\d.]+) s = [\d.]+ tok/s; (\d+) written in ([\d.]+) s")
SIZES = [(0, 32), (32, 64), (64, 128), (128, 256), (256, 512), (512, 1024), (1024, 2048), (2048, 4096), (4096, 16384), (16384, 1 << 30)]


def main():
    for path in sys.argv[1:]:
        by, drafts, kinds, requests = {}, [0] * 4, [0] * 6, []
        for line in open(path, encoding="utf-8", errors="replace"):
            if m := PASS.search(line):
                n, k, tokens, ms = int(m[1]), int(m[2]), float(m[3]), float(m[4])
                by[k] = (n, n * tokens, n * ms)
            if m := DRAFTS.search(line):
                drafts = [a + int(b) for a, b in zip(drafts, m.groups()[1:])]
            if m := KINDS.search(line):
                kinds = [a + int(b) for a, b in zip(kinds, m.groups())]
            if m := REQUEST.search(line):
                requests.append((int(m[3]), float(m[4]), int(m[5]), float(m[6])))
        print(f"== {path}")
        passes = sum(n for n, _, _ in by.values())
        if passes:
            tokens, ms = sum(t for _, t, _ in by.values()), sum(m for _, _, m in by.values())
            print(f"  {passes} passes wrote {tokens:.0f} tokens in {ms / 1000:.1f} s: {tokens / passes:.2f} tokens a pass, {ms / tokens:.2f} ms a token")
            made, kept, copied, copied_kept = drafts
            print(f"  drafts: {made} made, {kept} kept ({100 * kept / max(1, made):.1f}%); of them copied from the context {copied}, "
                  f"{copied_kept} kept ({100 * copied_kept / max(1, copied):.1f}%), {100 * copied_kept / tokens:.1f}% of the tokens")
            for name, i in (("thinking", 0), ("answers", 2), ("calls", 4)):
                if kinds[i + 1]:
                    print(f"  {name}: {kinds[i]} tokens in {kinds[i + 1]} passes, {kinds[i] / kinds[i + 1]:.2f} a pass, "
                          f"{100 * kinds[i] / max(1, kinds[0] + kinds[2] + kinds[4]):.1f}% of the tokens")
            print("  positions   passes  share   tokens  share   time s  share  tokens a pass  ms a pass  ms a token")
            for k in sorted(by):
                n, t, m = by[k]
                print(f"  {k:9d}  {n:7d}  {100 * n / passes:4.1f}%  {t:7.0f}  {100 * t / tokens:4.1f}%  {m / 1000:7.1f}  {100 * m / ms:4.1f}%  "
                      f"{t / n:13.2f}  {m / n:9.1f}  {m / t:10.2f}")
        if requests:
            run, read_s = sum(r[0] for r in requests), sum(r[1] for r in requests)
            written, write_s = sum(r[2] for r in requests), sum(r[3] for r in requests)
            print(f"  {len(requests)} requests read {run} tokens in {read_s:.1f} s ({run / max(read_s, 1e-9):.1f} tok/s) and wrote {written} in "
                  f"{write_s:.1f} s ({written / max(write_s, 1e-9):.1f} tok/s): reading is {100 * read_s / max(read_s + write_s, 1e-9):.1f}% of the time")
            print("  tokens run   requests   tokens  seconds  share of the reading   tok/s  ms a request")
            for lo, hi in SIZES:
                rows = [r for r in requests if lo <= r[0] < hi]
                if rows:
                    t, s = sum(r[0] for r in rows), sum(r[1] for r in rows)
                    name = f"{lo}-{hi - 1}" if hi < 1 << 30 else f"{lo}+"
                    print(f"  {name:>10}  {len(rows):9d}  {t:7d}  {s:7.2f}  {100 * s / max(read_s, 1e-9):19.1f}%  {t / max(s, 1e-9):6.1f}  {1000 * s / len(rows):12.1f}")


if __name__ == "__main__":
    main()
