"""ggml's K-quants Q4_K, Q5_K and Q6_K and its IQ4_XS in numpy: dequantized as ggml-quants.c does it,
and the products.

The engine's kernels (engine/src/kquants.rs on the CPU, kquant_kernels.rs on the GPU) are checked
against this. Each function below follows ggml-quants.c line by line (dequantize_row_q4_K,
get_scale_min_k4, dequantize_row_q5_K, dequantize_row_q6_K, dequantize_row_iq4_xs; the blocks are
ggml-common.h's block_q4_K, block_q5_K, block_q6_K and block_iq4_xs), in float32 as ggml computes it,
so a weight here is ggml's float to the bit.

    python -I lab/kquants.py selfcheck                 hand-made blocks decoded as their bits say (no model)
    python -I lab/kquants.py fixture MODEL OUT         real rows of the model's tensors of these packings, their
                                                       weights and W x for a fixed x, for the engine's tests
                                                       (KEYHOLE_KQ_FIXTURE=OUT cargo test ... kquant)

From another script:

    from kquants import dequantize, matvec              # dequantize(ggml_type, raw_bytes, count) -> float32[count]
"""
import os
import struct
import sys

import numpy as np

Q4_K, Q5_K, Q6_K, IQ4_XS = 12, 13, 14, 23  # ggml.h: GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS
# Bytes of 256 weights: 2*sizeof(ggml_half) + 12 + 128; the same + 256/8; sizeof(ggml_half) + 16 + 3*256/4;
# sizeof(ggml_half) + sizeof(uint16_t) + 256/64 + 256/2.
BLOCK = {Q4_K: 144, Q5_K: 176, Q6_K: 210, IQ4_XS: 136}
NAMES = {Q4_K: "Q4_K", Q5_K: "Q5_K", Q6_K: "Q6_K", IQ4_XS: "IQ4_XS"}
KVALUES_IQ4NL = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.int8)  # ggml-common.h


def fp16(two_bytes):
    """GGML_FP16_TO_FP32 of a column of little-endian halves: exact, subnormals included."""
    return np.ascontiguousarray(two_bytes).view("<f2")[:, 0].astype(np.float32)


def scale_min_k4(q):
    """get_scale_min_k4 for j = 0..7 of each block's 12 bytes q[n, 12]: scales and minimums, [n, 8] each."""
    sc, m = np.empty((len(q), 8), np.uint8), np.empty((len(q), 8), np.uint8)
    sc[:, :4] = q[:, 0:4] & 63  # j < 4: *d = q[j] & 63; *m = q[j + 4] & 63;
    m[:, :4] = q[:, 4:8] & 63
    sc[:, 4:] = (q[:, 8:12] & 0xF) | ((q[:, 0:4] >> 6) << 4)  # *d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4);
    m[:, 4:] = (q[:, 8:12] >> 4) | ((q[:, 4:8] >> 6) << 4)  # *m = (q[j+4] >>  4) | ((q[j-0] >> 6) << 4);
    return sc, m


def dequantize_q4_k(raw):
    """dequantize_row_q4_K: blocks of {d, dmin, scales[12], qs[128]} -> float32, 256 a block."""
    x = np.frombuffer(raw, np.uint8).reshape(-1, BLOCK[Q4_K])
    d, dmin = fp16(x[:, 0:2]), fp16(x[:, 2:4])  # const float d = ..(x[i].d); const float min = ..(x[i].dmin);
    sc, m = scale_min_k4(x[:, 4:16])
    q = x[:, 16:144]
    y = np.empty((len(x), 256), np.float32)
    for j in range(4):  # for (int j = 0; j < QK_K; j += 64), is = 2j
        d1, m1 = d * sc[:, 2 * j].astype(np.float32), dmin * m[:, 2 * j].astype(np.float32)  # d1 = d * sc; m1 = min * m;
        d2, m2 = d * sc[:, 2 * j + 1].astype(np.float32), dmin * m[:, 2 * j + 1].astype(np.float32)
        ql = q[:, 32 * j:32 * j + 32]
        y[:, 64 * j:64 * j + 32] = d1[:, None] * (ql & 0xF).astype(np.float32) - m1[:, None]  # *y++ = d1 * (q[l] & 0xF) - m1;
        y[:, 64 * j + 32:64 * j + 64] = d2[:, None] * (ql >> 4).astype(np.float32) - m2[:, None]  # *y++ = d2 * (q[l] >> 4) - m2;
    return y.reshape(-1)


def dequantize_q5_k(raw):
    """dequantize_row_q5_K: blocks of {d, dmin, scales[12], qh[32], qs[128]} -> float32, 256 a block."""
    x = np.frombuffer(raw, np.uint8).reshape(-1, BLOCK[Q5_K])
    d, dmin = fp16(x[:, 0:2]), fp16(x[:, 2:4])  # const float d = ..(x[i].d); const float min = ..(x[i].dmin);
    sc, m = scale_min_k4(x[:, 4:16])
    qh, q = x[:, 16:48], x[:, 48:176]
    y = np.empty((len(x), 256), np.float32)
    for j in range(4):  # for (int j = 0; j < QK_K; j += 64), is = 2j, ql += 32, u1 = 1 << 2j, u2 = 2 << 2j
        d1, m1 = d * sc[:, 2 * j].astype(np.float32), dmin * m[:, 2 * j].astype(np.float32)  # d1 = d * sc; m1 = min * m;
        d2, m2 = d * sc[:, 2 * j + 1].astype(np.float32), dmin * m[:, 2 * j + 1].astype(np.float32)
        u1, u2 = 1 << (2 * j), 2 << (2 * j)
        ql = q[:, 32 * j:32 * j + 32]
        lo = (ql & 0xF).astype(np.int32) + np.where(qh & u1, 16, 0)  # (ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)
        hi = (ql >> 4).astype(np.int32) + np.where(qh & u2, 16, 0)  # (ql[l]  >> 4) + (qh[l] & u2 ? 16 : 0)
        y[:, 64 * j:64 * j + 32] = d1[:, None] * lo.astype(np.float32) - m1[:, None]  # *y++ = d1 * (...) - m1;
        y[:, 64 * j + 32:64 * j + 64] = d2[:, None] * hi.astype(np.float32) - m2[:, None]  # *y++ = d2 * (...) - m2;
    return y.reshape(-1)


def dequantize_iq4_xs(raw):
    """dequantize_row_iq4_xs: blocks of {d, scales_h (u16), scales_l[4], qs[128]} -> float32, 256 a block."""
    x = np.frombuffer(raw, np.uint8).reshape(-1, BLOCK[IQ4_XS])
    d = fp16(x[:, 0:2])  # const float d = GGML_FP16_TO_FP32(x[i].d);
    scales_h = np.ascontiguousarray(x[:, 2:4]).view("<u2")[:, 0].astype(np.int32)
    scales_l = x[:, 4:8].astype(np.int32)
    qs = x[:, 8:136]
    y = np.empty((len(x), 256), np.float32)
    for ib in range(8):  # for (int ib = 0; ib < QK_K/32; ++ib), qs += 16
        ls = ((scales_l[:, ib // 2] >> (4 * (ib % 2))) & 0xF) | (((scales_h >> (2 * ib)) & 3) << 4)
        dl = d * (ls - 32).astype(np.float32)  # const float dl = d * (ls - 32);
        q = qs[:, 16 * ib:16 * ib + 16]
        y[:, 32 * ib:32 * ib + 16] = dl[:, None] * KVALUES_IQ4NL[q & 0xF].astype(np.float32)  # y[j+ 0] = dl * kvalues_iq4nl[qs[j] & 0xf];
        y[:, 32 * ib + 16:32 * ib + 32] = dl[:, None] * KVALUES_IQ4NL[q >> 4].astype(np.float32)  # y[j+16] = dl * kvalues_iq4nl[qs[j] >>  4];
    return y.reshape(-1)


def dequantize_q6_k(raw):
    """dequantize_row_q6_K: blocks of {ql[128], qh[64], scales[16] (int8), d} -> float32, 256 a block."""
    x = np.frombuffer(raw, np.uint8).reshape(-1, BLOCK[Q6_K])
    d = fp16(x[:, 208:210])
    y = np.empty((len(x), 256), np.float32)
    l = np.arange(32)
    is_ = l // 16  # int is = l/16;
    for n in range(2):  # for (int n = 0; n < QK_K; n += 128): ql += 64, qh += 32, sc += 8
        ql, qh = x[:, 64 * n:64 * n + 64], x[:, 128 + 32 * n:128 + 32 * n + 32]
        sc = x[:, 192 + 8 * n:192 + 8 * n + 8].view(np.int8).astype(np.float32)
        q1 = ((ql[:, l] & 0xF) | (((qh[:, l] >> 0) & 3) << 4)).astype(np.int8).astype(np.int32) - 32
        q2 = ((ql[:, l + 32] & 0xF) | (((qh[:, l] >> 2) & 3) << 4)).astype(np.int8).astype(np.int32) - 32
        q3 = ((ql[:, l] >> 4) | (((qh[:, l] >> 4) & 3) << 4)).astype(np.int8).astype(np.int32) - 32
        q4 = ((ql[:, l + 32] >> 4) | (((qh[:, l] >> 6) & 3) << 4)).astype(np.int8).astype(np.int32) - 32
        base = 128 * n
        y[:, base + l] = (d[:, None] * sc[:, is_ + 0]) * q1.astype(np.float32)  # y[l +  0] = d * sc[is + 0] * q1;
        y[:, base + l + 32] = (d[:, None] * sc[:, is_ + 2]) * q2.astype(np.float32)
        y[:, base + l + 64] = (d[:, None] * sc[:, is_ + 4]) * q3.astype(np.float32)
        y[:, base + l + 96] = (d[:, None] * sc[:, is_ + 6]) * q4.astype(np.float32)
    return y.reshape(-1)


def dequantize(typ, raw, count=None):
    """The first `count` (all, if None) weights of `raw`, a run of blocks of ggml type `typ`."""
    y = {Q4_K: dequantize_q4_k, Q5_K: dequantize_q5_k, Q6_K: dequantize_q6_k, IQ4_XS: dequantize_iq4_xs}[typ](raw)
    return y if count is None else y[:count]


def matvec(typ, raw, rows, cols, x):
    """W x in float64 for W of `rows` rows of `cols` weights as the file stores them."""
    w = dequantize(typ, raw, rows * cols).reshape(rows, cols)
    return w.astype(np.float64) @ np.asarray(x, np.float64)


def selfcheck():
    """Blocks made by hand, decoded as their bits say."""
    # Q4_K: d = 1, dmin = 0.5; scales and minimums of 0..63 written as get_scale_min_k4 reads them.
    sc = [1, 20, 33, 63, 17, 40, 58, 9]
    mn = [0, 31, 62, 5, 48, 16, 63, 33]
    s = [0] * 12
    for j in range(4):
        s[j] = sc[j] | (sc[j + 4] >> 4) << 6
        s[j + 4] = mn[j] | (mn[j + 4] >> 4) << 6
        s[j + 8] = (sc[j + 4] & 15) | (mn[j + 4] & 15) << 4
    codes = [(i % 16) | (15 - i % 16) << 4 for i in range(128)]
    block = bytes([0x00, 0x3C, 0x00, 0x38] + s + codes)
    y = dequantize(Q4_K, block)
    for j in range(256):
        c, l = divmod(j, 64)
        sub, code = (2 * c, l % 16) if l < 32 else (2 * c + 1, 15 - (l - 32) % 16)
        assert y[j] == np.float32(sc[sub] * code - 0.5 * mn[sub]), ("Q4_K", j, y[j])
    # Q5_K: Q4_K's head and codes, and fifth bits qh[l] = 37 l (mod 256): the low nibble of byte l of
    # chunk c takes bit 2c of qh[l], its high nibble bit 2c + 1.
    qh = [(37 * l) % 256 for l in range(32)]
    y = dequantize(Q5_K, bytes([0x00, 0x3C, 0x00, 0x38] + s + qh + codes))
    for j in range(256):
        c, l = divmod(j, 64)
        sub, code, bit = (2 * c, l % 16, (qh[l] >> (2 * c)) & 1) if l < 32 else (2 * c + 1, 15 - (l - 32) % 16, (qh[l - 32] >> (2 * c + 1)) & 1)
        assert y[j] == np.float32(sc[sub] * (code + 16 * bit) - 0.5 * mn[sub]), ("Q5_K", j, y[j])
    # IQ4_XS: d = 0.5, sub-block s's 6-bit scale ls[s]; byte j of a sub-block's 16: low nibble j, high 15 - j.
    ls = [0, 63, 32, 1, 40, 17, 31, 33]
    high, low = 0, [0] * 4
    for k, v in enumerate(ls):
        low[k // 2] |= (v & 15) << (4 * (k % 2))
        high |= ((v >> 4) & 3) << (2 * k)
    y = dequantize(IQ4_XS, bytes([0x00, 0x38]) + struct.pack("<H", high) + bytes(low + codes))
    for j in range(256):
        k, l = divmod(j, 32)
        level = int(KVALUES_IQ4NL[l if l < 16 else 15 - (l - 16)])
        assert y[j] == np.float32(0.5 * (ls[k] - 32) * level), ("IQ4_XS", j, y[j])
    # Q6_K: d = 0.25, the scale of group g is g - 8, weight j's 6-bit code j % 64.
    b = bytearray(210)
    for j in range(256):
        n, q, l, code = j // 128, j % 128 // 32, j % 32, j % 64
        at = 64 * n + l + 32 * (q % 2)
        b[at] |= (code & 15) if q < 2 else (code & 15) << 4
        b[128 + 32 * n + l] |= (code >> 4) << (2 * q)
    for g in range(16):
        b[192 + g] = (g - 8) & 0xFF
    b[208:210] = struct.pack("<H", 0x3400)
    y = dequantize(Q6_K, bytes(b))
    for j in range(256):
        assert y[j] == np.float32(0.25 * (j // 16 - 8) * (j % 64 - 32)), ("Q6_K", j, y[j])
    # The two together over several blocks: a row is its blocks one after another.
    two = dequantize(Q6_K, bytes(b) * 3)
    assert np.array_equal(two, np.tile(y, 3))
    print("selfcheck: Q4_K, Q5_K, Q6_K and IQ4_XS blocks decode as their bits say, 256 weights each")


def fixture(model, out):
    """Rows of the model's tensors in these packings, from experts and from dense matrices: their bytes, a fixed x,
    their weights and W x, in the layout engine/src/kquants.rs's tests read. Of each packing the file holds, in its
    first layer that has one of each: an expert's gate or up (expert 5's first rows, and the last expert's last), an
    expert's down (an expert's last rows), and a dense matrix (rows from its middle, and its last)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from gguf_bytes import header

    _, tensors = header(model)
    order = sorted(tensors, key=lambda n: (int(n.split(".")[1]) if n.startswith("blk.") else -1, n))
    picks = []  # name, first row, rows
    for typ in BLOCK:
        named = [n for n in order if tensors[n][1] == typ and len(tensors[n][0]) >= 2]
        gate = next((n for n in named if n.endswith(("ffn_gate_exps.weight", "ffn_up_exps.weight"))), None)
        down = next((n for n in named if n.endswith("ffn_down_exps.weight")), None)
        dense = next((n for n in named if "_exps." not in n), None)
        if gate:
            ff, experts = tensors[gate][0][1], tensors[gate][0][2]
            picks += [(gate, 5 * ff, 48), (gate, experts * ff - 24, 24)]
        if down:
            cols = tensors[down][0][1]
            picks.append((down, 7 * cols + cols - 72, 72))
        if dense:
            rows = int(np.prod(tensors[dense][0][1:]))
            picks += [(dense, rows // 2, 16), (dense, rows - 8, 8)]
    rng = np.random.default_rng(20261128)
    with open(model, "rb") as f, open(out, "wb") as o:
        o.write(struct.pack("<I", len(picks)))
        for name, row0, rows in picks:
            dims, typ, offset, _ = tensors[name]
            cols, row_bytes = dims[0], dims[0] // 256 * BLOCK[typ]
            f.seek(offset + row0 * row_bytes)
            raw = f.read(rows * row_bytes)
            x = rng.uniform(-1, 1, cols).astype(np.float32)
            w = dequantize(typ, raw)
            y = w.reshape(rows, cols).astype(np.float64) @ x.astype(np.float64)
            o.write(struct.pack("<III", typ, rows, cols) + raw + x.tobytes() + w.tobytes() + y.tobytes())
            print(f"{name}: {NAMES[typ]}, rows {row0} to {row0 + rows - 1} of {cols}, |w| up to {np.abs(w).max():.4g}, |W x| up to {np.abs(y).max():.4g}")
    print(f"wrote {out}: {len(picks)} matrices")


if __name__ == "__main__":
    if sys.argv[1:2] == ["selfcheck"]:
        selfcheck()
    elif sys.argv[1:2] == ["fixture"] and len(sys.argv) == 4:
        fixture(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
