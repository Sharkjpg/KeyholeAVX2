"""What Qwen3.8-Flash-Next's routing looks like, from the lab's check file: no model run, no rig.

    python lab/qroute.py MODEL.gguf CHECK.bin [WARM.bin]

MODEL.gguf is either shard of the model (only the 48 routers are read, 251 MB), CHECK.bin the
lab reference's check file (`lab/qwen4.py model-check`: the experts' input h' and the picks at
every layer and token). It answers, for ideas that would read fewer experts or read them earlier:

1. How the weight of a token's ten experts is spread: how many of the ten carry most of it.
2. How well a layer's picks can be told one or two layers early, from an earlier layer's h'.
3. With WARM.bin (a routing trace, `engine run --learn`): of the picks the tiers do not hold,
   how much of the layer's weight they carry (what never waiting would have to replace).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_bytes  # noqa: E402
import qtiers  # noqa: E402

E, USED = 512, 10


def check(path):
    b = open(path, "rb").read()
    layers, tokens, n, vocab, used, experts = (int(x) for x in np.frombuffer(b[:24], "<u4"))
    assert (used, experts) == (USED, E)
    at = 24 + 4 * tokens
    h = np.frombuffer(b, "<f4", tokens * layers * n, at).reshape(tokens, layers, n)
    at += 4 * tokens * layers * n
    picks = np.frombuffer(b, "<u2", tokens * layers * used, at).reshape(tokens, layers, used).astype(np.int64)
    return h, picks


def routers(model):
    """[layer][expert][2560], from whichever shard holds the tensors."""
    folder, name = os.path.split(model)
    shards = [os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.startswith(name.split("-0000")[0]) and f.endswith(".gguf")]
    for path in shards:
        meta, tensors = gguf_bytes.header(path)
        if "blk.0.ffn_gate_inp.weight" in tensors:
            out = []
            with open(path, "rb") as f:
                for l in range(48):
                    dims, kind, offset, size = tensors[f"blk.{l}.ffn_gate_inp.weight"]
                    assert kind == 0 and tuple(dims) == (2560, E), (dims, kind)
                    f.seek(offset)
                    out.append(np.frombuffer(f.read(4 * 2560 * E), "<f4").reshape(E, 2560))
            return np.stack(out)
    raise SystemExit("no shard of the model holds the routers")


def softmax(r):
    r = r - r.max(-1, keepdims=True)
    p = np.exp(r)
    return p / p.sum(-1, keepdims=True)


def main(model, check_file, warm=None):
    h, picks = check(check_file)
    w = routers(model)
    tokens, layers, _ = h.shape
    pi = np.stack([softmax(h[:, l] @ w[l].T) for l in range(layers)], 1)  # [token][layer][512]
    order = np.argsort(-pi, -1)
    mine = np.sort(order[..., :USED], -1)
    same = (mine == np.sort(picks, -1)).all(-1).mean()
    print(f"{tokens} tokens, {layers} layers; the picks recomputed here are the check file's at {100 * same:.1f}% of (token, layer)")
    assert same > 0.99, "the router is not what this script takes it to be"

    top = np.take_along_axis(pi, order[..., :USED], -1)  # the ten, largest first
    kept = top.sum(-1)  # of the softmax over all 512
    omega = top / kept[..., None]
    cum = omega.cumsum(-1)
    print("1. the weight of the ten experts, largest first (mean over tokens and layers):")
    print("   each:      ", " ".join(f"{x:5.1f}%" for x in 100 * omega.mean((0, 1))))
    print("   together:  ", " ".join(f"{x:5.1f}%" for x in 100 * cum.mean((0, 1))))
    for level in (0.90, 0.95, 0.99):
        need = (cum < level).sum(-1) + 1
        print(f"   experts needed for {100 * level:.0f}% of the weight: {need.mean():.2f} on average; {100 * (need <= 5).mean():.0f}% of the time five or fewer")
    print(f"   the ten hold {100 * kept.mean():.1f}% of the weight over all 512; the eleventh would add {100 * np.take_along_axis(pi, order[..., USED:USED + 1], -1).mean():.2f}%")
    by_layer = (cum < 0.95).sum(-1).mean(0) + 1
    print("   experts for 95%, by layer:", " ".join(f"{x:.1f}" for x in by_layer))

    print("2. a layer's picks told early, from the experts' input of an earlier layer (share of the ten found):")
    for ahead in (1, 2, 4):
        line = []
        for width in (10, 20, 40):
            found = []
            for l in range(layers - ahead):
                guess = np.argsort(-(h[:, l] @ w[l + ahead].T), -1)[:, :width]
                found.append([len(set(guess[t]) & set(picks[t, l + ahead])) / USED for t in range(tokens)])
            line.append(f"{100 * np.mean(found):.1f}% with a guess of {width}")
        print(f"   {ahead} layer{'s' if ahead > 1 else ''} early: " + ", ".join(line))

    if warm:
        vram, ram = qtiers.start(qtiers.trace(warm))
        held = np.zeros(layers * E, bool)
        held[list(vram)] = True
        held[list(ram)] = True
        ids = order[..., :USED] + (np.arange(layers) * E)[None, :, None]
        missed = ~held[ids]
        print(f"3. with the tiers as {os.path.basename(warm)} leaves them (no token of this text seen yet):")
        print(f"   picks not held: {100 * missed.mean():.1f}% of picks, carrying {100 * (omega * missed).sum(-1).mean():.1f}% of a layer's weight")
        rank = np.where(missed)[2]
        print(f"   a pick not held is the layer's number {rank.mean() + 1:.1f} of ten on average; {100 * (rank < 3).mean():.0f}% of them are among its three heaviest")
        worst = (omega * missed).sum(-1)
        print(f"   layers of a token that lose over 20% of their weight: {100 * (worst > 0.2).mean():.1f}%; over 50%: {100 * (worst > 0.5).mean():.1f}%")


if __name__ == "__main__":
    assert abs(softmax(np.array([[0.0, 0.0]])).sum() - 1) < 1e-12
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(*sys.argv[1:4])
