"""What the references of the picture encoders share (lab/qwen4_vision.py, lab/glimmer_vision.py), in numpy alone: PNG files in and out,
Pillow's resize, a picture's rows as the engine reads them, and rows against rows.
"""
import math
import os
import struct
import zlib

import numpy as np


def png_read(path):
    """An 8-bit, not interlaced PNG (gray, RGB, palette, gray and alpha, RGBA) as uint8 [H, W, 3].
    Alpha is dropped, not blended, as llama.cpp's loader (stb_image asked for 3 channels) does."""
    data = open(path, "rb").read()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"{path} is not a PNG"
    pos, idat, plte = 8, [], None
    while pos < len(data):
        n, kind = struct.unpack(">I4s", data[pos : pos + 8])
        body = data[pos + 8 : pos + 8 + n]
        pos += 12 + n
        if kind == b"IHDR":
            w, h, depth, ctype, _, _, interlace = struct.unpack(">IIBBBBB", body)
        elif kind == b"PLTE":
            plte = np.frombuffer(body, np.uint8).reshape(-1, 3)
        elif kind == b"IDAT":
            idat.append(body)
        elif kind == b"IEND":
            break
    assert depth == 8 and interlace == 0, f"{path}: only 8-bit, not interlaced PNGs are read here"
    ch = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[ctype]
    raw = np.frombuffer(zlib.decompress(b"".join(idat)), np.uint8).reshape(h, 1 + w * ch)
    img = np.zeros((h, w * ch), np.uint8)
    prev = np.zeros(w * ch, np.int64)
    for y in range(h):
        f, line = raw[y, 0], raw[y, 1:].astype(np.int64)
        assert f <= 4, f"{path}: unknown PNG filter {f}"
        if f == 0:  # None
            cur = line
        elif f == 1:  # Sub: each byte adds the same channel of the pixel to its left
            cur = np.cumsum(line.reshape(w, ch), axis=0).reshape(-1) & 255
        elif f == 2:  # Up
            cur = (line + prev) & 255
        else:  # Average (3) and Paeth (4) depend on the byte just decoded: one byte at a time
            cur, up = line.tolist(), prev.tolist()
            for i in range(w * ch):
                a = cur[i - ch] if i >= ch else 0
                b, c = up[i], (up[i - ch] if i >= ch else 0)
                if f == 3:
                    cur[i] = (cur[i] + (a + b) // 2) & 255
                else:
                    p = a + b - c
                    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                    cur[i] = (cur[i] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
            cur = np.array(cur, np.int64)
        img[y], prev = cur, cur
    img = img.reshape(h, w, ch)
    if ctype == 3:
        return plte[img[..., 0]]
    return np.repeat(img[..., :1], 3, axis=2) if ch <= 2 else img[..., :3].copy()


def png_write(path, rgb):
    """uint8 [H, W, 3] as an RGB PNG, every row unfiltered."""
    h, w, _ = rgb.shape
    raw = np.concatenate([np.zeros((h, 1), np.uint8), rgb.reshape(h, w * 3)], axis=1).tobytes()
    chunk = lambda kind, body: struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def cubic(x):
    """Pillow's bicubic filter, a = -0.5, two pixels wide on either side."""
    x, a = abs(x), -0.5
    return ((a + 2) * x - (a + 3)) * x * x + 1 if x < 1 else (((x - 5) * x + 8) * x - 4) * a if x < 2 else 0.0


def lanczos(x):
    """Pillow's Lanczos filter, three pixels wide on either side."""
    sinc = lambda v: math.sin(math.pi * v) / (math.pi * v) if v else 1.0
    return sinc(x) * sinc(x / 3) if -3 <= x < 3 else 0.0


WIDE = {cubic: 2.0, lanczos: 3.0}  # a filter's pixels on either side


def resize(rgb, w2, h2, filter=cubic):
    """llama.cpp's resize (mtmd-image.cpp resize_pillow, a copy of Pillow's): the filter widened by the ratio when shrinking, weights
    rounded to 22 fractional bits, a horizontal pass to uint8 and then a vertical one."""
    def side(img, n_out):  # over the first axis
        n_in, out = len(img), np.empty((n_out,) + img.shape[1:], np.uint8)
        scale = n_in / n_out
        fs = max(scale, 1.0)
        support = WIDE[filter] * fs
        for o in range(n_out):
            c = (o + 0.5) * scale
            lo, hi = max(int(c - support + 0.5), 0), min(int(c + support + 0.5), n_in)
            ws = [filter((x + lo - c + 0.5) / fs) for x in range(hi - lo)]
            total = sum(ws)
            ws = [v / total if total != 0 else v for v in ws]
            fixed = np.array([int(v * (1 << 22) + (-0.5 if v < 0 else 0.5)) for v in ws], np.int64)  # truncated toward zero, as Pillow
            out[o] = np.clip((np.tensordot(fixed, img[lo:hi].astype(np.int64), 1) + (1 << 21)) >> 22, 0, 255)
        return out

    if w2 != rgb.shape[1]:
        rgb = side(rgb.transpose(1, 0, 2), w2).transpose(1, 0, 2)
    if h2 != rgb.shape[0]:
        rgb = side(rgb, h2)
    return rgb


def rows(npy, nx, out):
    """A picture's rows (`embed`'s .npy, nx tokens wide) as `engine vision` writes them, for `engine verify --picture`:
    u32 nx, u32 ny, then f32 [ny * nx][width], little-endian."""
    e = np.load(npy).astype("<f4")
    nx = int(nx)
    assert e.shape[0] % nx == 0, f"{e.shape[0]} rows are no grid {nx} wide"
    open(out, "wb").write(struct.pack("<II", nx, e.shape[0] // nx) + e.tobytes())
    print(f"{npy}: {nx} x {e.shape[0] // nx} tokens of {e.shape[1]} -> {out}")


def compare(*paths):
    """Image embeddings against the first: relative difference per token and in all, cosine, largest gap."""
    ref = np.load(paths[0]).astype(np.float64)
    for p in paths[1:]:
        e = np.load(p).astype(np.float64)
        assert e.shape == ref.shape, f"{p}: {e.shape}, {paths[0]}: {ref.shape}"
        rel = np.linalg.norm(e - ref, axis=1) / np.linalg.norm(ref, axis=1)
        cos = (e * ref).sum(1) / np.linalg.norm(e, axis=1) / np.linalg.norm(ref, axis=1)
        print(f"{os.path.basename(p)} vs {os.path.basename(paths[0])}: {e.shape[0]} tokens; relative difference "
              f"{np.linalg.norm(e - ref) / np.linalg.norm(ref):.2e} in all, per token median {np.median(rel):.2e} max {rel.max():.2e}; "
              f"cosine min {cos.min():.6f}; largest |difference| {np.abs(e - ref).max():.3e} (largest |value| {np.abs(ref).max():.2f})")
