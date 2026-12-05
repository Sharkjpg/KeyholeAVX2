"""Read a GGUF header and report bytes of weights by tensor group, and bytes read per token.

Header only: no tensor data is loaded. Other scripts use header() to find the tensor data.

    python lab/gguf_bytes.py models/gpt-oss-120b-GGUF/gpt-oss-120b-MXFP4.gguf
"""
import collections
import math
import os
import re
import struct
import sys

SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def read(f, fmt):
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]


def string(f):
    return f.read(read(f, "<Q")).decode("utf-8", "replace")


def value(f, t, whole=False):
    if t in SCALARS:
        return read(f, SCALARS[t])
    if t == 8:
        return string(f)
    if t == 9:
        et, n = read(f, "<I"), read(f, "<Q")
        items = [value(f, et) for _ in range(n)]
        return items if n <= 8 or whole else f"<array of {n}>"
    raise ValueError(f"unknown GGUF value type {t}")


def header(path, keep=()):
    """Parse a GGUF header: (metadata, tensors), tensors[name] = (dims, ggml type, file offset, bytes).

    dims are in file order, innermost first. bytes runs to the next tensor, so it includes
    up to 31 bytes of alignment padding. Long arrays (the vocabulary) are dropped unless
    their key is in `keep`.
    """
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"
        version, n_tensors, n_kv = read(f, "<I"), read(f, "<Q"), read(f, "<Q")
        meta = {"gguf.version": version}
        for _ in range(n_kv):
            key = string(f)
            meta[key] = value(f, read(f, "<I"), key in keep)
        infos = []
        for _ in range(n_tensors):
            name = string(f)
            dims = [read(f, "<Q") for _ in range(read(f, "<I"))]
            infos.append((name, dims, read(f, "<I"), read(f, "<Q")))
        align = meta.get("general.alignment", 32)
        data_start = (f.tell() + align - 1) // align * align
    order = sorted(infos, key=lambda t: t[3])
    ends = [t[3] for t in order[1:]] + [size - data_start]
    return meta, {name: (dims, typ, data_start + off, end - off) for (name, dims, typ, off), end in zip(order, ends)}


def sizes(meta, tensors):
    """(layers, experts per layer, experts used per token, bytes of all experts, bytes of the
    embedding table, bytes of everything else).

    llama.cpp names per-expert tensors *_exps. The router (ffn_gate_inp) is read in full.
    """
    layers, n_exp, used = (meta[next(k for k in meta if k.endswith(s))] for s in ("block_count", "expert_count", "expert_used_count"))
    expert = sum(t[3] for name, t in tensors.items() if "_exps" in name)
    emb = sum(t[3] for name, t in tensors.items() if name.startswith("token_embd"))
    return layers, n_exp, used, expert, emb, sum(t[3] for t in tensors.values()) - expert - emb


def main(path):
    size = os.path.getsize(path)
    meta, tensors = header(path)
    print(f"\n{os.path.basename(path)}: GGUF v{meta['gguf.version']}, {len(tensors)} tensors, {size / 1e9:.2f} GB")
    for k in sorted(meta):
        if re.search(r"block_count|expert|embedding_length|feed_forward|head_count|context_length|vocab_size|file_type|architecture", k):
            print(f"  {k} = {meta[k]}")

    groups = collections.defaultdict(lambda: [0, 0, set()])  # group -> [bytes, weights, types]
    for name, (dims, typ, _, nbytes) in tensors.items():
        group = re.sub(r"blk\.\d+\.", "blk.N.", name)
        g = groups[group]
        g[0] += nbytes
        g[1] += math.prod(dims)
        g[2].add((typ, tuple(dims)))
    print(f"  {'tensor group':44} {'GB':>8} {'weights':>14} {'bits/w':>7}  (ggml type, dims of one)")
    for group, (b, n, types) in sorted(groups.items(), key=lambda kv: -kv[1][0]):
        print(f"  {group:44} {b / 1e9:8.3f} {n:14,d} {8 * b / n:7.2f}  {sorted(types)[0]}")

    layers, n_exp, used, expert, emb, rest = sizes(meta, tensors)
    per_token = rest + expert * used / n_exp
    print(f"  layers {layers}, experts {n_exp}, used per token {used}")
    print(f"  expert weights {expert / 1e9:.2f} GB total; one expert {expert / layers / n_exp / 1e6:.2f} MB")
    print(f"  token embedding table {emb / 1e9:.2f} GB (one row per token); everything else {rest / 1e9:.3f} GB (read in full by every token)")
    print(f"  exact inference reads {per_token / 1e9:.3f} GB per token: {expert * used / n_exp / 1e9:.3f} GB experts + {rest / 1e9:.3f} GB fixed")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
