"""A served session's reads, request by request, from the engine's log (KEYHOLE_TURNS and KEYHOLE_TIMES set).

    python -I lab/logreads.py LOG [LOG...]

For each request: the tokens its read ran and the read's seconds (its line "msg_N: P prompt tokens, K kept, R run
in S s"), the seconds of the read's pairs of pieces (their lines "the pair: ... ms a layer, T s"; a whole piece
prints no such line, so a read of more than a pair's tokens counts only its pair), and the lines the engine
printed inside the read, from its line "now msg_N: reading" to its own line: the account of the reply before,
which a server prints before each prompt's read after the first, comes first in them. Of those, the lines of a
draft step ("    step ..."), which builds before the server's account went reply by reply printed for every step
since the load (`results/qwen4-35b.md`, "A served session's account of its runs"). Counts and seconds only:
nothing of what was said is read.
"""
import re
import sys

READING = re.compile(r"^now msg_(\d+): reading")
REQUEST = re.compile(r"^msg_(\d+): (\d+) prompt tokens, (\d+) kept, (\d+) run in ([\d.]+) s")
PAIR = re.compile(r"^  the pair: [\d.]+ ms a layer, ([\d.]+) s")


def main():
    for path in sys.argv[1:]:
        rows, current, lines, steps, pairs, total, all_steps = [], None, 0, 0, 0.0, 0, 0
        for raw in open(path, "rb"):
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            step = line.startswith("    step ")
            total, all_steps = total + 1, all_steps + step
            if current is None:
                if m := READING.match(line):
                    current, lines, steps, pairs = int(m[1]), 0, 0, 0.0
                continue
            lines, steps = lines + 1, steps + step
            if m := PAIR.match(line):
                pairs += float(m[1])
            if (m := REQUEST.match(line)) and int(m[1]) == current:
                rows.append((current, int(m[2]), int(m[4]), float(m[5]), pairs, lines, steps))
                current = None
        print(f"== {path}: {total} lines, {all_steps} of them draft steps")
        print("    msg  prompt tokens   run  read s  its pairs' s  the rest s  lines in the read  of them draft steps")
        for n, prompt, run, secs, pair_s, ls, st in rows:
            print(f"  {n:>5} {prompt:>14} {run:>5} {secs:>7.2f} {pair_s:>13.2f} {secs - pair_s:>11.2f} {ls:>18} {st:>20}")


if __name__ == "__main__":
    main()
