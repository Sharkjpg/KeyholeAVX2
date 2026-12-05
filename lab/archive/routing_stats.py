"""OLMoE routing statistics on the eval set: how routing weight is spread over the 8 routed
experts, and how concentrated expert use is (what an expert cache would see).

    python lab/archive/routing_stats.py
"""
import torch

from lab import Lab, Trick

lab = Lab()
lab.set_bits(8)  # int8 storage so the model fits in VRAM; routing barely moves at 8 bits
ids = lab.eval_ids()
weights, picks = [], [[] for _ in lab.blocks]


class Spy(Trick):
    def gate(self, layer, w):
        weights.append(w.cpu())
        return super().gate(layer, w)


moe = lab.moe


def spying_moe(layer, x):
    h = x.reshape(-1, x.shape[-1])
    block = lab.blocks[layer]
    probs = torch.softmax(torch.nn.functional.linear(h, block.gate.weight.float()), dim=-1)
    picks[layer].append(torch.topk(probs, block.gate.top_k, dim=-1).indices.cpu())
    return moe(layer, x)


lab.moe, lab.trick = spying_moe, Spy()
with torch.no_grad():
    for i in range(0, len(ids), 4):
        lab.model(ids[i : i + 4].to(lab.device), use_cache=False)

w = torch.cat(weights)  # [layers x tokens, 8], largest first
share = (w / w.sum(1, keepdim=True)).mean(0)
ratio = w[:, -1] / w[:, 0]
print("mean share of routed weight by rank:", " ".join(f"{s:.3f}" for s in share))
print("cumulative, top 1..8:               ", " ".join(f"{s:.3f}" for s in share.cumsum(0)))
print(f"the 8 routed weights sum to {w.sum(1).mean():.3f} of the softmax over all 64 experts")
print(f"weight of 8th / weight of 1st: median {ratio.median():.3f}, 10th pct {ratio.quantile(0.1):.3f}, 90th pct {ratio.quantile(0.9):.3f}")

# Per layer: share of all expert uses that go to the N most-used experts over the whole
# eval set. This is what a static hot set of N experts per layer would serve.
cover = []
for p in picks:
    counts = torch.bincount(torch.cat(p).flatten(), minlength=64).float()
    cover.append((counts.sort(descending=True).values / counts.sum()).cumsum(0))
cover = torch.stack(cover).mean(0)
print("share of expert uses served by the N most-used of 64 experts, mean over layers:")
for n in (8, 16, 24, 32, 48):
    print(f"  N={n:2}: {cover[n - 1]:.3f}   (uniform use: {n / 64:.3f})")
