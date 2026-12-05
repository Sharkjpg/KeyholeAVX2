"""How close two runs of `engine chats --save` are: at how many positions the most likely
next token is the same, and how many of the router's picks are the same.

    python lab/same.py A.bin B.bin

A run over fewer chats is compared on the positions both have (the first chats).
"""
import sys

import numpy as np


def load(path):
    raw = np.fromfile(path, dtype=np.uint8)
    layers = int(raw[:4].view("<u4")[0])
    rows = raw[4:].reshape(-1, 4 + 4 * layers)  # per position: the token (u32), then [layer][4] experts
    return rows[:, :4].copy().view("<u4").ravel(), rows[:, 4:].reshape(len(rows), layers, 4)


(top_a, picks_a), (top_b, picks_b) = load(sys.argv[1]), load(sys.argv[2])
n = min(len(top_a), len(top_b))
top_a, top_b, picks_a, picks_b = top_a[:n], top_b[:n], picks_a[:n], picks_b[:n]
shared = (picks_a[..., :, None] == picks_b[..., None, :]).any(-1)  # [position, layer, pick]: B picked it too
print(f"{n} positions, {picks_a.shape[1]} layers")
print(f"  same most likely next token: {np.mean(top_a == top_b):.2%}")
print(f"  router picks the same: {shared.mean():.2%} of picks; all four in {shared.all(-1).mean():.2%} of (position, layer)")
differ = np.flatnonzero(~shared.all((1, 2)))
print(f"  positions whose picks differ anywhere: {len(differ)}" + (f", the first at {differ[0]}" if len(differ) else ""))
