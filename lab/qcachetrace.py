"""The processor's cache as a tier, on a routing trace: would reading a layer's lately used RAM experts into
the cache, before the layer's picks are known, name the experts the CPU then computes? `qcache.py` asked it of
Qwen3.8-Flash-Next's picks; this asks it of any run recorded with `engine run ... --learn`, with the engine's
rule for what VRAM holds replayed on the way (the warm-up's most used at the load, a prompt's trades by pieces
of 1,024, then up to MOVES moves a written token by the experts used lately, as `tiers.rs` plans them). Counts
only, no clock, one thread; numpy.

    python -I lab/qcachetrace.py WARM.bin RUN.bin PROMPT_TOKENS VRAM_EXPERTS [MOVES]

WARM.bin is the launchers' warm-up (engine/fixtures/qwen4-35b-warm-wiki-1200.bin), RUN.bin the run's routing
(the prompt's, then the written tokens'), VRAM_EXPERTS what VRAM holds, MOVES the moves a written token (8).
For each written token and layer the M experts RAM holds that the layer used most lately are taken as read
ahead (M of 1 to 8). Prints the share of RAM's picks so named, what is read for it, and how many of RAM's
picks the layer had used within the last k tokens.
"""
import sys

import numpy as np

MARGIN, HALF = 2.0, 32.0  # tiers.rs LEAD: the margin of uses a move needs, and the half-life in tokens of an expert's use


def read_trace(path):
    raw = np.fromfile(path, dtype=np.uint8)
    layers, tokens, used, experts = np.frombuffer(raw[:16].tobytes(), dtype="<u4")
    return raw[16:].reshape(tokens, layers, used).astype(np.int64), int(experts)


def main():
    warm, experts = read_trace(sys.argv[1])
    run, _ = read_trace(sys.argv[2])
    start, vram = int(sys.argv[3]), int(sys.argv[4])
    moves = int(sys.argv[5]) if len(sys.argv) > 5 else 8
    layers, used = run.shape[1], run.shape[2]
    prompt, written = run[:start], run[start:]
    layer = np.arange(layers)[:, None]

    def counts(routing):
        c = np.zeros((layers, experts), dtype=np.int64)
        for l in range(layers):
            c[l] = np.bincount(routing[:, l, :].ravel(), minlength=experts)
        return c

    # The load: the warm-up's most used, of equals the lower number first.
    hot = np.zeros(layers * experts, dtype=bool)
    hot[np.argsort(-counts(warm).ravel(), kind="stable")[:vram]] = True
    hot = hot.reshape(layers, experts)
    score, seen = np.zeros((layers, experts)), np.zeros((layers, experts))
    last = np.full((layers, experts), -10 ** 9)  # the token at which a layer last used an expert
    now = 0

    def use(picks, t):
        nonlocal now
        now += 1
        score[layer, picks] = score[layer, picks] * np.exp2(-(now - seen[layer, picks]) / HALF) + 1.0
        seen[layer, picks] = now
        last[layer, picks] = t

    # The prompt: each piece trades its most picked that VRAM lacks for VRAM's least picked.
    for at in range(0, start, 1024):
        uses = counts(prompt[at:at + 1024])
        for l in range(layers):
            ups = [e for e in np.argsort(-uses[l], kind="stable") if not hot[l, e]]
            downs = [e for e in np.argsort(uses[l], kind="stable") if hot[l, e]]
            for up, down in zip(ups, downs):
                if uses[l, up] - uses[l, down] <= MARGIN:
                    break
                hot[l, up], hot[l, down] = True, False
        for t in range(at, min(start, at + 1024)):
            use(prompt[t], t)

    ahead_of = (1, 2, 3, 4, 6, 8)
    ram_picks = 0
    named, read = dict.fromkeys(ahead_of, 0), dict.fromkeys(ahead_of, 0)
    within = dict.fromkeys((1, 2, 4, 8, 16), 0)
    for i, picks in enumerate(written):
        t = start + i
        in_ram = ~hot[layer, picks]
        n = in_ram.sum(axis=1)
        ram_picks += n.sum()
        for l in range(layers):
            cold = np.nonzero(~hot[l])[0]
            lately = cold[np.argsort(-last[l, cold], kind="stable")]
            mine = picks[l][in_ram[l]]
            for m in ahead_of:
                ahead = lately[:m]
                ahead = ahead[last[l, ahead] > -10 ** 8]
                read[m] += len(ahead)
                named[m] += np.isin(mine, ahead).sum()
            for k in within:
                within[k] += (t - last[l, mine] <= k).sum()
        use(picks, t)
        # A token's moves: in each layer its pick in RAM used most lately against VRAM's used least lately.
        s = score * np.exp2(-(now - seen) / HALF)
        wanted = []
        for l in np.nonzero(n)[0]:
            ups = picks[l][in_ram[l]]
            up = ups[np.lexsort((ups, -s[l, ups]))[0]]
            downs = np.nonzero(hot[l])[0]
            if len(downs):
                down = downs[np.lexsort((downs, s[l, downs]))[0]]
                if s[l, up] - s[l, down] > MARGIN:
                    wanted.append((-(s[l, up] - s[l, down]), l * experts + up, l, up, down))
        for _, _, l, up, down in sorted(wanted)[:moves]:
            hot[l, up], hot[l, down] = True, False

    tokens = len(written)
    print(f"{vram} experts in VRAM, {moves} moves a token, {tokens} written tokens: RAM holds {100 * ram_picks / (tokens * layers * used):.1f}% "
          f"of the picks, {ram_picks / tokens:.1f} a token, {ram_picks / tokens / layers:.2f} a layer")
    print("  of RAM's picks, those the layer had used within the last k tokens: " + ", ".join(f"k={k}: {100 * within[k] / ram_picks:.1f}%" for k in within))
    for m in ahead_of:
        print(f"  the {m} lately used a layer read ahead: {100 * named[m] / ram_picks:5.1f}% of RAM's picks named, "
              f"{read[m] / tokens / layers:.2f} experts read a layer for {named[m] / tokens / layers:.2f} used")


if __name__ == "__main__":
    main()
