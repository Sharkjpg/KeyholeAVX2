"""Rewrite a GGUF with some tensors in another type: BF16 -> Q8_0 or F16, as gguf-py's converter quantizes.

    python -I lab/gguf_retype.py IN.gguf OUT.gguf KIND=TYPE ...   (KIND: a name's part after "blk.N." without
                                                                    ".weight", or a whole name; TYPE: q8_0 or f16)

Made for OpenUncensored's Qwen4-35B-A3B-Uncensored, whose 8-bit file has eleven kinds of small tensors in BF16 where
the stock file has them in Q8_0 or F16 (docs/qwen4-35b.md, "An uncensored copy").

The key-value section is copied byte for byte; the tensor infos are written again with the new types and offsets;
every other tensor's bytes are copied as they are. Q8_0 as gguf-py's `__quantize_q8_0_rows`: blocks of 32, d = amax / 127
stored as f16, q = round-half-away(x * (1 / d)). F16 as numpy's float32 -> float16 (round to nearest even, as ggml's).
"""
import re
import struct
import sys

import numpy as np

F32, F16, Q8_0, BF16 = 0, 1, 8, 30
BLOCK = {Q8_0: (32, 34), 20: (32, 18), 2: (32, 18)}  # Q8_0, IQ4_NL, Q4_0: (values, bytes) a block
SCALAR = {F32: 4, F16: 2, BF16: 2}
SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def nbytes(typ, dims):
    n = int(np.prod(dims, dtype=np.int64))
    if typ in SCALAR:
        return n * SCALAR[typ]
    per, size = BLOCK[typ]
    assert dims[0] % per == 0, (typ, dims)
    return n // per * size


def header(f):
    assert f.read(4) == b"GGUF"
    version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

    def string():
        (n,) = struct.unpack("<Q", f.read(8))
        return f.read(n).decode("utf8")

    def skip(t):
        if t == 8:
            string()
        elif t == 9:
            et, n = struct.unpack("<IQ", f.read(12))
            for _ in range(n):
                skip(et) if et in (8, 9) else f.read(SIZES[et])
        else:
            return f.read(SIZES[t])

    alignment = 32
    for _ in range(n_kv):
        key = string()
        (t,) = struct.unpack("<I", f.read(4))
        raw = skip(t)
        if key == "general.alignment":
            (alignment,) = struct.unpack("<I", raw)
    kv_end = f.tell()
    tensors = []
    for _ in range(n_tensors):
        name = string()
        (nd,) = struct.unpack("<I", f.read(4))
        dims = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
        typ, offset = struct.unpack("<IQ", f.read(12))
        tensors.append([name, dims, typ, offset])
    info_end = f.tell()
    data = (info_end + alignment - 1) // alignment * alignment
    return version, n_kv, kv_end, tensors, alignment, data


def bf16_to_f32(raw):
    return (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def q8_0(x):
    blocks = x.reshape(-1, 32)
    d = np.abs(blocks).max(axis=-1, keepdims=True) / 127
    with np.errstate(divide="ignore"):
        inv = np.where(d == 0, 0, 1 / d)
    v = blocks * inv
    q = (np.sign(v) * np.floor(np.abs(v) + 0.5)).astype(np.int8)
    out = np.empty((blocks.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def main(src, dst, rules):
    want = {}
    for rule in rules:
        kind, typ = rule.split("=")
        want[kind] = {"q8_0": Q8_0, "f16": F16}[typ.lower()]
    with open(src, "rb") as f:
        version, n_kv, kv_end, tensors, alignment, data = header(f)
        f.seek(0)
        head = f.read(kv_end)
    changed = 0
    plan = []
    for name, dims, typ, offset in tensors:
        kind = re.sub(r"^blk\.\d+\.", "", name).removesuffix(".weight")
        new = want.get(kind, want.get(name, typ))
        if new != typ:
            assert typ == BF16, f"{name} is type {typ}, not BF16"
            changed += 1
        plan.append((name, dims, typ, offset, new))
    # The tensor infos with the new types, each tensor's data at the next multiple of the alignment.
    infos, at = bytearray(), 0
    placed = []
    for name, dims, typ, offset, new in plan:
        raw = name.encode("utf8")
        infos += struct.pack("<Q", len(raw)) + raw + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims)
        infos += struct.pack("<IQ", new, at)
        placed.append(at)
        at = (at + nbytes(new, dims) + alignment - 1) // alignment * alignment
    with open(src, "rb") as f, open(dst, "wb") as out:
        out.write(head)
        out.write(infos)
        out.write(b"\0" * ((-out.tell()) % alignment))
        start = out.tell()
        for (name, dims, typ, offset, new), where in zip(plan, placed):
            f.seek(data + offset)
            raw = f.read(nbytes(typ, dims))
            if new != typ:
                x = bf16_to_f32(raw)
                raw = q8_0(x) if new == Q8_0 else x.astype(np.float16).tobytes()
            assert len(raw) == nbytes(new, dims)
            out.write(b"\0" * (start + where - out.tell()))
            out.write(raw)
    print(f"{changed} tensors retyped of {len(tensors)}; {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
