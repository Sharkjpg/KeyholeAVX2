"""A file of Qwen4-35B-A3B in other packings (unsloth's, docs/quants.md) against the model's 8-bit file, tensor by
tensor. Both are quantized from the same weights, so a tensor decoded from either is the same matrix within the
coarser packing's rounding, block by block. A decoder that read some blocks wrongly (a scale's bits, a code's fifth
bit, a nibble's place) would put those blocks far off. So this holds lab/kquants.py's decoders, which the engine's are
held to the bit (the fixture of `lab/kquants.py fixture`), to a reading of the same weights through another packing
whose decoder is not theirs (Q8_0's).

For each packing of each kind of tensor the file holds in a packing the 8-bit file does not (the first layer of each
run of layers of one packing; the drafting block's left out): an expert's three matrices (expert 3), the first ROWS
rows of a dense matrix, ROWS rows of the embedding and of the n-gram table from all over the table. Printed: the
error's size over the tensor's (|a - b| / |b|), and over every block of 32 weights its size against its row's
(the median and the largest, and the largest against its own block's size), rows of next to nothing left out of the
blocks (the embedding's reserved tokens: some 1e-6 a weight, where a K-quant's d rounds to zero in fp16).

    python -I lab/qquants.py FILE.gguf Q8_FILE.gguf [ROWS]
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I leaves the script's own directory out
import kquants
from qwen4 import Qwen4

NAMES = {0: "F32", 1: "F16", 2: "Q4_0", 7: "Q5_1", 8: "Q8_0", 20: "IQ4_NL", 30: "BF16", **kquants.NAMES}
torch.set_grad_enabled(False)


def rows_of(m, name, rows):
    """Which rows of tensor `name` to compare: (first row, count) runs."""
    dims = m.tensors[name][0]
    total = int(np.prod(dims[1:]))
    if name.endswith("_exps.weight"):
        per = dims[1]  # rows of one expert's matrix
        return [(3 * per, per)]
    if name in ("token_embd.weight", "per_layer_token_embd.weight"):
        picks = np.linspace(0, total - 64, rows // 64).astype(np.int64)
        return [(int(p), 64) for p in picks]
    return [(0, min(rows, total))]


def main(path, q8_path, rows=512):
    a_model, b_model = Qwen4(path), Qwen4(q8_path)
    seen = set()
    print(f"{'tensor':40s} {'packing':8s} {'8-bit':8s} {'rows':>7s}  {'|a-b|/|b|':>9s}  blocks of 32 against their rows: median, largest")
    for name in sorted(a_model.tensors, key=lambda n: (int(n.split(".")[1]) if n.startswith("blk.") else -1, n)):
        dims, typ = a_model.tensors[name][:2]
        layer = int(name.split(".")[1]) if name.startswith("blk.") else -1
        kind = name.split(".", 2)[2] if layer >= 0 else name
        if layer >= a_model.layers or len(dims) < 2 or name not in b_model.tensors:
            continue
        other = b_model.tensors[name][1]
        if typ == other or (kind, typ) in seen:
            continue
        seen.add((kind, typ))
        a = torch.cat([a_model.rows(name, s, n) for s, n in rows_of(a_model, name, rows)]).double()
        b = torch.cat([b_model.rows(name, s, n) for s, n in rows_of(b_model, name, rows)]).double()
        whole = ((a - b).norm() / b.norm()).item()
        # Rows of next to nothing (the embedding's reserved tokens, some 1e-6 a weight, where a K-quant's d
        # rounds to 0 in fp16) are left out of the blocks: there either packing is all rounding.
        row_rms = b.square().mean(1, keepdim=True).sqrt()
        kept = (row_rms >= 1e-3 * row_rms.median()).flatten()
        a, b, row_rms = a[kept], b[kept], row_rms[kept]
        blocks = ((a - b).view(a.shape[0], -1, 32).square().mean(-1).sqrt() / row_rms).flatten()
        # The largest one against its own size: a block of large weights is off by as much of its own size as any.
        worst = blocks.argmax().item()
        wa, wb = a.reshape(-1, 32)[worst], b.reshape(-1, 32)[worst]
        own = ((wa - wb).norm() / wb.norm()).item()
        left = f", {int((~kept).sum())} rows of next to nothing left out" if (~kept).any() else ""
        print(f"{name:40s} {NAMES[typ]:8s} {NAMES[other]:8s} {a.shape[0]:7d}  {whole:9.4f}  {blocks.median().item():.4f}, {blocks.max().item():.4f} (of its own size {own:.4f}){left}")


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], *(int(v) for v in sys.argv[3:]))
