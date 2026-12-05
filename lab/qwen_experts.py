"""The routed experts of qwen4exp (Qwen3.8-Flash-Next) read from its GGUF and computed here on
their own, for the engine's store and kernels to be checked against.

    python lab/qwen_experts.py synth OUT                         # a small model in the file's layout (below)
    python lab/qwen_experts.py check MODEL OUT.bin [LAYER EXPERT] [LEVELS.bin]  # one expert's input and output, for `engine check`

With LEVELS.bin (a table of levels for `engine --small-ram`: u32 layers, then per layer gate, up
and down the level of each of the 16 codes, f32), each weight is d * level[code] instead.

MODEL is any file of a model split by llama.cpp's gguf-split (NAME-00001-of-00002.gguf: the
settings; -00002: the tensors). An expert is what llama.cpp computes (src/models/qwen4exp.cpp,
build_moe_ffn with LLM_FFN_SILU and no clamp): down(silu(gate x) * (up x)), no biases. Its
matrices are IQ4_NL as ggml-quants.c's dequantize_row_iq4_nl reads them: blocks of 32 weights
in 18 bytes, an fp16 scale d, then 16 bytes whose low nibbles are weights 0..15 and high
nibbles weights 16..31, weight = d * IQ4NL[code].

`synth` writes OUT-00001-of-00002.gguf and OUT-00002-of-00002.gguf (4 MB): 2 layers of 3
experts, 2 used, 1280 wide, gate and up 320 rows, random codes, scales of either sign from
2^-14 to 2^-6 with every 16th a subnormal and one a zero; and OUT-levels.bin, a table that
takes each code to the nearest of 8 levels, other ones for each layer and matrix.
"""
import os
import re
import struct
import sys

import numpy as np

from gguf_bytes import header

IQ4_NL = 20
IQ4NL = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float64)
PARTS = ("gate", "up", "down")


def files(path):
    """Every file of the model `path` is one of."""
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", path)
    if not m:
        return [path]
    count = int(m.group(2))
    return [path[: m.start()] + f"-{i:05d}-of-{count:05d}.gguf" for i in range(1, count + 1)]


def model(path):
    """(settings, tensors) of all the model's files; tensors[name] = (file, dims, type, offset)."""
    meta, tensors = {}, {}
    for f in files(path):
        m, t = header(f)
        meta.update({k: v for k, v in m.items() if k not in meta})
        tensors.update({name: (f, dims, typ, off) for name, (dims, typ, off, _) in t.items()})
    return meta, tensors


def iq4nl(raw, rows, cols, levels=IQ4NL):
    """IQ4_NL bytes -> float64 weights [rows, cols], each d * levels[code]."""
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18)
    d = b[:, :2].copy().view("<f2").astype(np.float64)
    codes = np.concatenate([b[:, 2:] & 15, b[:, 2:] >> 4], axis=1)
    return (levels[codes] * d).reshape(rows, cols)


def expert(path, layer, e, table=None):
    """gate, up and down of expert e of a layer, as float64 matrices [out, in]; with a table of
    levels ([layer][part][code]), in the 3-bit form it gives."""
    meta, tensors = model(path)
    out = []
    for i, part in enumerate(PARTS):
        f, dims, typ, off = tensors[f"blk.{layer}.ffn_{part}_exps.weight"]
        assert typ == IQ4_NL, f"{part} is ggml type {typ}"
        cols, rows, n = dims
        size = rows * cols // 32 * 18
        with open(f, "rb") as fh:
            fh.seek(off + e * size)
            out.append(iq4nl(fh.read(size), rows, cols, IQ4NL if table is None else table[layer][i].astype(np.float64)))
    return out


def check(model_path, out_path, layer=1, e=2, levels=None):
    """One expert on x = sin(0.1 i), computed in float64: u32 layer, u32 expert, then the input
    and the output as little-endian f32 (the format `engine check` reads)."""
    layer, e = int(layer), int(e)
    table = None if levels is None else np.fromfile(levels, "<f4")[1:].reshape(-1, 3, 16)
    gate, up, down = expert(model_path, layer, e, table)
    x = np.sin(np.arange(gate.shape[1], dtype=np.float32) * np.float32(0.1)).astype(np.float32)
    g, u = gate @ x.astype(np.float64), up @ x.astype(np.float64)
    y = down @ (g / (1 + np.exp(-g)) * u)
    with open(out_path, "wb") as f:
        f.write(np.array([layer, e], dtype="<u4").tobytes())
        f.write(x.astype("<f4").tobytes() + y.astype("<f4").tobytes())
    print(f"layer {layer} expert {e}: |y| largest {np.abs(y).max():.4g}, written to {out_path}")


def kv(key, typ, payload):
    k = key.encode()
    return struct.pack("<Q", len(k)) + k + struct.pack("<I", typ) + payload


def string(s):
    return struct.pack("<Q", len(s.encode())) + s.encode()


def gguf(path, settings, tensors):
    """A GGUF v3 file: settings as `kv` makes them, tensors [(name, dims, type, bytes)]."""
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(settings)) + b"".join(settings)
    at, data = 0, b""
    for name, dims, typ, raw in tensors:
        head += string(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", typ, at)
        data += raw + b"\0" * (-len(raw) % 32)
        at = len(data)
    with open(path, "wb") as f:
        f.write(head + b"\0" * (-len(head) % 32) + data)


def synth(out):
    layers, experts, used, cols, ff = 2, 3, 2, 1280, 320
    rng = np.random.default_rng(1)

    def matrix(blocks):
        h = (rng.integers(0, 1024, blocks) | rng.integers(1, 10, blocks) << 10 | rng.integers(0, 2, blocks) << 15).astype("<u2")
        h[::16] &= 0x83FF  # subnormal
        h[5] = 0
        return np.concatenate([h.view(np.uint8).reshape(-1, 2), rng.integers(0, 256, (blocks, 16), dtype=np.uint8)], axis=1).tobytes()

    tensors = []
    for l in range(layers):
        for part in PARTS:
            dims = [ff, cols, experts] if part == "down" else [cols, ff, experts]
            tensors.append((f"blk.{l}.ffn_{part}_exps.weight", dims, IQ4_NL, matrix(experts * ff * cols // 32)))
    split = lambda i: [kv("split.no", 2, struct.pack("<H", i)), kv("split.count", 2, struct.pack("<H", 2)), kv("split.tensors.count", 5, struct.pack("<i", len(tensors)))]
    u32 = lambda key, v: kv(f"qwen4exp.{key}", 4, struct.pack("<I", v))
    settings = [kv("general.architecture", 8, string("qwen4exp")), u32("block_count", layers), u32("embedding_length", cols), u32("expert_count", experts), u32("expert_used_count", used), u32("expert_feed_forward_length", ff)]
    gguf(f"{out}-00001-of-00002.gguf", settings + split(0), [])
    gguf(f"{out}-00002-of-00002.gguf", split(1), tensors)
    print(f"{out}-0000[12]-of-00002.gguf: {sum(os.path.getsize(f'{out}-0000{i}-of-00002.gguf') for i in (1, 2)) / 1e6:.1f} MB")
    eight = np.sort(rng.uniform(-127, 113, (layers, 3, 8)), axis=2)
    nearest = np.abs(IQ4NL[None, None, :, None] - eight[:, :, None, :]).argmin(axis=3)
    table = np.take_along_axis(eight, nearest, axis=2)  # [layer][part][code]
    with open(f"{out}-levels.bin", "wb") as f:
        f.write(np.array([layers], "<u4").tobytes() + table.astype("<f4").tobytes())


if __name__ == "__main__":
    {"synth": synth, "check": check}[sys.argv[1]](*sys.argv[2:])
