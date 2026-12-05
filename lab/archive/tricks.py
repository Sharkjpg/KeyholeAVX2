"""Tricks: ways to read fewer bytes of weights per token. One class per idea (results/archive/frontier.csv has their scores)."""
import torch

from lab import Trick


def _mix(keep, w, renorm):
    """Optionally rescale the kept weights so they sum to what all routed experts summed to."""
    if renorm:
        w = w * (w.sum(1, keepdim=True) / (w * keep).sum(1, keepdim=True))
    return keep, w


class DropExperts(Trick):
    """Adaptive expert count: drop routed experts whose weight is below tau x the top weight.

    The top expert always runs. Its rows: results/archive/frontier.csv
    """

    def __init__(self, tau, renorm=False):
        self.tau, self.renorm = tau, renorm
        self.name = f"drop(tau={tau}{',renorm' if renorm else ''})"

    def gate(self, layer, w):
        keep = w >= self.tau * w[:, :1]
        keep[:, 0] = True
        return _mix(keep, w, self.renorm)


class TopK(Trick):
    """Fixed expert count: the non-adaptive control for DropExperts."""

    def __init__(self, k, renorm=False):
        self.k, self.renorm = k, renorm
        self.name = f"topk(k={k}{',renorm' if renorm else ''})"

    def gate(self, layer, w):
        keep = torch.zeros_like(w, dtype=torch.bool)
        keep[:, : self.k] = True
        return _mix(keep, w, self.renorm)
