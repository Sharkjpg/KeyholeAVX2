"""Qwen3.8-Flash-Next's vision encoder read straight from its projector GGUF: a picture to the
embeddings the text model reads, exact, on the CPU. Ornith-1.5's two projector files
(`mmproj-Ornith-1.5-35B-BF16.gguf`, `mmproj-Ornith-1.5-122B-BF16.gguf`) are the same encoder with
BF16 weights and another width out (2,048 and 3,072, the text model's): it reads them too, the
width from the header (docs/qwen4-vision.md section 13).

docs/qwen4-vision.md is the model; the sections named below are that document's. Weights are
read from the projector file (`mmproj-...-Q8_0.gguf`) by offset and decoded to fp32 with
lab/qwen4.py's decoders; all math is fp32. The picture is prepared as llama.cpp b12675 prepares
it (section 2): an 8-bit PNG, resized with Pillow's bicubic filter to a multiple of 32 pixels
when it is not one already, scaled to [-1, 1].

    python -I lab/qwen4_vision.py selfcheck                              # no model: PNG, sizes, resize, orders, rotary
    python -I lab/qwen4_vision.py images OUTDIR                          # the test pictures, made here and by Windows' GDI+
    python -I lab/qwen4_vision.py embed MMPROJ PNG OUT.npy [--tanh-merger] [--like-llama-cpu] [--bug NAME] [--max-tokens N]
    python -I lab/qwen4_vision.py compare A.npy B.npy [C.npy ...]        # image embeddings against each other
    python -I lab/qwen4_vision.py rows ROWS.npy NX OUT.bin               # rows as `engine vision` writes them, for `engine verify --picture`
    python -I lab/qwen4_vision.py probs STATE_DIR PROMPT.json SERVER.json  # a text pass against llama-server's probabilities
    python -I lab/qwen4_vision.py backends SERVER_GPU.json SERVER_CPU.json # llama-server against itself
    python -I lab/qwen4_vision.py sizes                                  # tokens a picture costs, both size rules

`--tanh-merger` uses the tanh form of GELU in the merger, as llama.cpp does; the model (the
transformers reference) uses the exact one there. It is not the model: it shows how much of the
gap to llama.cpp is that. `--like-llama-cpu` also rounds activations as llama.cpp's CPU code
does (8-bit blocks before a Q8_0 product, f16 before the F16 one, bf16 before a BF16 one, q, k
and v of its flash attention, GELU through an f16 table): what is left between that and
llama.cpp's CPU run is everything else. `--bug swap-axes|raster-merge|no-pos-table` makes one deliberate mistake, to show
what a mistake looks like beside those distances. An image prompt then runs through the text model with lab/qwen4.py,
given a PROMPT.json of tokens, M-RoPE positions and the image's embeddings
(lab/qwen4_vision_llama.py writes it); lab/qwen4-vision-check.sh does all of it as rig jobs.
"""
import base64
import json
import math
import os
import struct
import subprocess
import sys
import zlib

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I leaves the script's own directory out
from gguf_bytes import header
from qwen4 import BF16, BYTES32, F16, Q8_0, decode, q8, rope

PATCH, MERGE, FACTOR = 16, 2, 32  # pixels per patch side; patches per merged token side; pixels per token side
EPS = 1e-6
torch.set_grad_enabled(False)


# ---- section 2: from a file to pixels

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


def target_size(w, h, min_tokens=8, max_tokens=4096):
    """The size a w x h picture is resized to: llama.cpp's rule (mtmd-image.cpp calc_size_preserved_ratio,
    in f32 as there). Each side to the nearest multiple of 32 (half to even); if the area then exceeds
    max_tokens tokens of 32 x 32 pixels, both sides scaled down by one factor and rounded down; below
    min_tokens, scaled up and rounded up. llama.cpp's defaults are 8 and 4,096 tokens; the model's own
    processor uses 64 and 16,384 (preprocessor_config.json), and Python floats."""
    f32, f = np.float32, FACTOR
    near = lambda x: int(np.rint(f32(x) / f32(f))) * f
    w2, h2 = max(f, near(w)), max(f, near(h))
    if w2 * h2 > max_tokens * f * f:
        beta = np.sqrt(f32(h) * f32(w) / f32(max_tokens * f * f))
        w2, h2 = (max(f, int(np.floor(f32(v) / beta / f32(f))) * f) for v in (w, h))
    elif w2 * h2 < min_tokens * f * f:
        beta = np.sqrt(f32(min_tokens * f * f) / (f32(h) * f32(w)))
        w2, h2 = (int(np.ceil(f32(v) * beta / f32(f))) * f for v in (w, h))
    return w2, h2


def resize(rgb, w2, h2):
    """llama.cpp's resize (mtmd-image.cpp resize_pillow, a copy of Pillow's): bicubic with a = -0.5, the
    filter widened by the ratio when shrinking, weights rounded to 22 fractional bits, a horizontal
    pass to uint8 and then a vertical one."""
    def cubic(x):
        x, a = abs(x), -0.5
        return ((a + 2) * x - (a + 3)) * x * x + 1 if x < 1 else (((x - 5) * x + 8) * x - 4) * a if x < 2 else 0.0

    def weights(n_in, n_out):
        scale = n_in / n_out
        fs = max(scale, 1.0)
        support = 2.0 * fs
        W = np.zeros((n_out, n_in), np.int64)
        for o in range(n_out):
            c = (o + 0.5) * scale
            lo, hi = max(int(c - support + 0.5), 0), min(int(c + support + 0.5), n_in)
            ws = [cubic((x + lo - c + 0.5) / fs) for x in range(hi - lo)]
            total = sum(ws)
            for i, v in enumerate(ws):
                v = v / total if total != 0 else v
                W[o, lo + i] = int(v * (1 << 22) + (-0.5 if v < 0 else 0.5))  # truncated toward zero, as Pillow
        return W

    out = rgb.astype(np.int64)
    if w2 != out.shape[1]:
        out = np.clip((np.einsum("ox,yxc->yoc", weights(out.shape[1], w2), out) + (1 << 21)) >> 22, 0, 255)
    if h2 != out.shape[0]:
        out = np.clip((np.einsum("oy,yxc->oxc", weights(out.shape[0], h2), out) + (1 << 21)) >> 22, 0, 255)
    return out.astype(np.uint8)


def pixels(rgb, max_tokens=4096):
    """uint8 [H, W, 3] -> fp32 [H', W', 3] in [-1, 1] at the size the encoder takes (section 2)."""
    w2, h2 = target_size(rgb.shape[1], rgb.shape[0], max_tokens=max_tokens)
    if (w2, h2) != (rgb.shape[1], rgb.shape[0]):
        rgb = resize(rgb, w2, h2)
    f32 = np.float32
    return (rgb.astype(f32) / f32(255) - f32(0.5)) / f32(0.5)


# ---- sections 3 and 4: the encoder

def merge_order(gh, gw):
    """Row and column of each patch in the order the encoder holds them: merged tokens row by row,
    and within one the four patches top-left, top-right, bottom-left, bottom-right."""
    i = torch.arange(gh * gw)
    by, bx, dy, dx = i // (4 * (gw // 2)), (i // 4) % (gw // 2), (i // 2) % 2, i % 2
    return by * 2 + dy, bx * 2 + dx


def vision_rope(v, rows, cols):
    """2D rotary on [n, heads, 72]: dims 0..17 turn by row * 10000^(-k/18), dims 18..35 by column, in
    pairs (i, i + 36) (section 4)."""
    inv = 10000.0 ** (-torch.arange(18, dtype=torch.float64) / 18)
    ang = torch.cat([rows.double()[:, None] * inv, cols.double()[:, None] * inv], dim=1)  # [n, 36]
    cos, sin = ang.cos().float()[:, None, :], ang.sin().float()[:, None, :]
    a, b = v[..., :36], v[..., 36:]
    return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)


class Vision:
    def __init__(self, path):
        meta, self.tensors = header(path, keep=("clip.vision.is_deepstack_layers",))
        m = lambda key: meta["clip.vision." + key]
        assert meta["clip.projector_type"] == "qwen3vl_merger" and m("patch_size") == PATCH and m("spatial_merge_size") == MERGE
        self.layers, self.d, self.heads = m("block_count"), m("embedding_length"), m("attention.head_count")
        assert (self.layers, self.d, self.heads, m("feed_forward_length")) == (27, 1152, 16, 4304)
        self.out = m("projection_dim")  # the text model's width: 2560 (Flash-Next), 2048 and 3072 (Ornith-1.5's 35B and 122B)
        assert self.tensors["mm.2.weight"][0] == [4 * self.d, self.out] and not any(meta.get("clip.vision.is_deepstack_layers", []))
        assert m("image_mean") == [0.5] * 3 and m("image_std") == [0.5] * 3
        self.file = open(path, "rb")
        self.tanh_merger = False  # True: the merger's GELU as llama.cpp computes it; not the model
        self.like_llama_cpu = False  # True: activations rounded as llama.cpp's CPU code rounds them; not the model
        self.bug = None  # a deliberate mistake, to show what one looks like (embed --bug)

    def mm(self, x, name):
        """x [n, in] times a tensor's matrix, transposed. Like llama.cpp's CPU code: x rounded to 8-bit blocks
        before a Q8_0 matrix, to f16 before an F16 one and to bf16 before a BF16 one."""
        typ = self.tensors[name][1]
        if self.like_llama_cpu and typ in (Q8_0, F16, BF16):
            x = q8(x) if typ == Q8_0 else x.half().float() if typ == F16 else x.bfloat16().float()
        return x @ self.W(name).T

    def gelu(self, x, approximate):
        if self.like_llama_cpu:  # llama.cpp's CPU GELU is a table of f16 inputs to f16 outputs
            return F.gelu(x.half().float(), approximate="tanh").half().float()
        return F.gelu(x, approximate=approximate)

    def W(self, name):
        """A whole tensor as fp32 [rows, row length], read from the file."""
        dims, typ, off = self.tensors[name][:3]
        n = math.prod(dims)
        self.file.seek(off)
        raw = np.fromfile(self.file, np.uint8, n * BYTES32[typ] // 32)
        return decode(torch.from_numpy(raw), typ).view(-1, dims[0])

    def pos_embed(self, rows, cols, gh, gw):
        """The learned 48 x 48 table resampled to the patch grid: bilinear, corners aligned (section 3)."""
        table, side = self.W("v.position_embd.weight"), 48  # row r * 48 + c is grid row r, column c
        def taps(i, size):
            src = i.float() * (side - 1) / max(size - 1, 1)
            lo = src.floor()
            return lo.long(), (lo.long() + 1).clamp(max=side - 1), src - lo
        y0, y1, fy = taps(rows, gh)
        x0, x1, fx = taps(cols, gw)
        t = lambda y, x: table[y * side + x]
        return ((1 - fy) * (1 - fx))[:, None] * t(y0, x0) + ((1 - fy) * fx)[:, None] * t(y0, x1) + (fy * (1 - fx))[:, None] * t(y1, x0) + (fy * fx)[:, None] * t(y1, x1)

    def block(self, l, h, rows, cols):
        p, n, d = f"v.blk.{l}.", h.shape[0], self.d
        vec = lambda name: self.W(p + name).flatten()
        lin = lambda x, name: self.mm(x, p + name + ".weight") + vec(name + ".bias")
        x = F.layer_norm(h, (d,), vec("ln1.weight"), vec("ln1.bias"), EPS)
        qkv = lin(x, "attn_qkv").view(n, 3, self.heads, d // self.heads)
        rows, cols = (cols, rows) if self.bug == "swap-axes" else (rows, cols)
        q, k, v = vision_rope(qkv[:, 0], rows, cols), vision_rope(qkv[:, 1], rows, cols), qkv[:, 2]
        if self.like_llama_cpu:  # its flash attention takes q, k and v in f16
            q, k, v = q.half().float(), k.half().float(), v.half().float()
        o = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1).contiguous())  # every patch reads every patch
        h = h + lin(o.transpose(0, 1).reshape(n, d), "attn_out")
        x = F.layer_norm(h, (d,), vec("ln2.weight"), vec("ln2.bias"), EPS)
        return h + lin(self.gelu(lin(x, "ffn_up"), "tanh"), "ffn_down")

    def encode(self, img):
        """fp32 [H, W, 3] in [-1, 1], H and W multiples of 32 -> [H/32 * W/32, out], merged tokens row by row."""
        H, Wd = img.shape[:2]
        gh, gw = H // PATCH, Wd // PATCH
        assert gh % 2 == 0 and gw % 2 == 0
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)  # [3, H, W]
        x = x.reshape(3, gh // 2, 2, PATCH, gw // 2, 2, PATCH).permute(1, 4, 2, 5, 0, 3, 6).reshape(gh * gw, 3 * PATCH * PATCH)
        # A still picture is both frames of the 3D patch, so the two temporal slices of the kernel add up.
        w = self.W("v.patch_embd.weight").view(self.d, -1) + self.W("v.patch_embd.weight.1").view(self.d, -1)
        rows, cols = merge_order(gh, gw)
        h = x @ w.T + self.W("v.patch_embd.bias").flatten() + (0 if self.bug == "no-pos-table" else self.pos_embed(rows, cols, gh, gw))
        for l in range(self.layers):
            h = self.block(l, h, rows, cols)
        h = F.layer_norm(h, (self.d,), self.W("v.post_ln.weight").flatten(), self.W("v.post_ln.bias").flatten(), EPS)
        if self.bug == "raster-merge":  # four patches side by side in a row, instead of a 2 x 2 square
            h = h[torch.argsort(rows * gw + cols)]
        h = self.mm(h.reshape(-1, 4 * self.d), "mm.0.weight") + self.W("mm.0.bias").flatten()
        h = self.gelu(h, "tanh" if self.tanh_merger else "none")
        return self.mm(h, "mm.2.weight") + self.W("mm.2.bias").flatten()


# ---- commands

def embed(mmproj, png, out, *opts):
    max_tokens = int(opts[opts.index("--max-tokens") + 1]) if "--max-tokens" in opts else 4096
    model = Vision(mmproj)
    model.tanh_merger = "--tanh-merger" in opts
    model.like_llama_cpu = "--like-llama-cpu" in opts
    model.bug = opts[opts.index("--bug") + 1] if "--bug" in opts else None
    assert model.bug in (None, "swap-axes", "raster-merge", "no-pos-table")
    img = pixels(png_read(png), max_tokens)
    e = model.encode(img).numpy()
    np.save(out, e)
    print(f"{png}: {img.shape[1]} x {img.shape[0]} pixels, {e.shape[0]} tokens of {e.shape[1]} -> {out}")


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


def steps_against(srv, n_prompt, reply, logp_at, name):
    """llama-server's steps against another model's log-probabilities logp_at(i) (a dict id -> log p) for as
    long as both read the same reply: the same most likely token, and KL(llama.cpp || other) over llama.cpp's
    ten most likely tokens that the other has (llama.cpp's own probabilities over the whole vocabulary)."""
    same, kls, n = 0, [], 0
    for i, step in enumerate(srv["completion_probabilities"]):
        if i > len(reply) or srv["tokens"][:i] != reply[:i]:
            print(f"  from step {i} on the two read different replies: not compared")
            break
        top, other = step["top_logprobs"], logp_at(i)
        mine = max(other, key=other.get)
        shared = [t for t in top if t["id"] in other]
        kl = sum(math.exp(t["logprob"]) * (t["logprob"] - other[t["id"]]) for t in shared)
        same, n = same + (mine == top[0]["id"]), n + 1
        kls.append(kl)
        print(f"  step {i:2d}: llama.cpp {top[0]['id']:6d} {top[0]['token']!r:16} p {math.exp(top[0]['logprob']):.3f} | {name} {mine:6d} p {math.exp(other[mine]):.3f}"
              f" | KL over {len(shared)} of its top {len(top)}: {kl:.2e}")
    print(f"same most likely token at {same} of {n}; KL over llama.cpp's top tokens: mean {np.mean(kls):.2e}, max {np.max(kls):.2e}")
    print(f"llama.cpp wrote: {srv['content']!r}")


def probs(state_dir, prompt_json, server_json):
    """Our logits at the end of the image prompt and at each reply token against llama-server's."""
    spec, srv = json.load(open(prompt_json)), json.load(open(server_json))
    logp = torch.from_numpy(np.load(os.path.join(state_dir, "logits.npy"))).double().log_softmax(-1)
    n_prompt = spec["n_prompt"]
    assert logp.shape[0] == len(spec["tokens"]), "STATE_DIR is a pass over other tokens"
    def ours(i):
        lp = logp[n_prompt - 1 + i]
        ids = set(lp.topk(10).indices.tolist()) | {t["id"] for t in srv["completion_probabilities"][i]["top_logprobs"]}
        return {j: lp[j].item() for j in ids}
    steps_against(srv, n_prompt, spec["tokens"][n_prompt:], ours, "ours")


def backends(a_json, b_json):
    """llama.cpp against itself: two llama-server runs (GPU and CPU) on the same image prompt."""
    a, b = json.load(open(a_json)), json.load(open(b_json))
    other = lambda i: {t["id"]: t["logprob"] for t in b["completion_probabilities"][i]["top_logprobs"]}
    steps_against(a, a["timings"]["prompt_n"], b["tokens"][:-1], other, "other")
    print(f"the other wrote: {b['content']!r}")


def sizes():
    """What a picture costs in tokens, by llama.cpp's limits and by the model's own."""
    for name, w, h in [("screenshot 1920 x 1080", 1920, 1080), ("screenshot 2560 x 1440", 2560, 1440), ("laptop 1366 x 768", 1366, 768),
                       ("phone photo 4032 x 3024", 4032, 3024), ("phone photo 1600 x 1200", 1600, 1200), ("page, A4 at 300 dpi 2480 x 3508", 2480, 3508),
                       ("page, A4 at 150 dpi 1240 x 1754", 1240, 1754), ("small icon 64 x 64", 64, 64)]:
        cells = []
        for lo, hi in ((8, 4096), (64, 16384)):
            w2, h2 = target_size(w, h, lo, hi)
            cells.append(f"{w2} x {h2}: {w2 // 32} x {h2 // 32} = {w2 * h2 // 1024} tokens, {w2 * h2 // 256} patches")
        print(f"{name:34} llama.cpp {cells[0]:48} model {cells[1]}")


GDI = r"""Add-Type -AssemblyName System.Drawing
function Save-Text($path, $w, $h, $lines, $size, $mono) {
  $bmp = New-Object System.Drawing.Bitmap $w, $h
  $g = [System.Drawing.Graphics]::FromImage($bmp)
  $g.TextRenderingHint = [System.Drawing.Text.TextRenderingHint]::AntiAliasGridFit
  $g.Clear([System.Drawing.Color]::White)
  $face = if ($mono) { 'Consolas' } else { 'Arial' }
  $font = New-Object System.Drawing.Font $face, $size
  $y = 8
  foreach ($line in $lines) { $g.DrawString($line, $font, [System.Drawing.Brushes]::Black, 10, $y); $y += $size * 1.6 }
  if ($mono) {
    $g.FillRectangle([System.Drawing.Brushes]::SteelBlue, 0, 0, $w, 30)
    $g.DrawString('main.rs - editor', (New-Object System.Drawing.Font 'Arial', 12), [System.Drawing.Brushes]::White, 8, 6)
  }
  $bmp.Save($path, [System.Drawing.Imaging.ImageFormat]::Png)
}
Save-Text '%OUT%\gdi-ocr.png' 512 128 @('Seven red boxes ship on', 'Tuesday at 4:15.') 26 $false
Save-Text '%OUT%\gdi-page.png' 640 384 @('', 'fn main() {', '    let total = 3 + 4;', '    println!("{}", total);', '}', '', '// error[E0425]: cannot find value') 16 $true
$code = @('') + (1..40 | ForEach-Object { "    let value_$_ = compute($_, ""row $_"").unwrap_or_default(); // step $_ of 40" })
Save-Text '%OUT%\gdi-screen.png' 1920 1080 $code 14 $true
"""


def images(out):
    """The test pictures. Shapes are drawn here; text is drawn by Windows' GDI+ (a PNG with its own
    filters, read back by png_read) and written again as plain RGB, so every program reads the same pixels."""
    os.makedirs(out, exist_ok=True)
    yy, xx = np.mgrid[0:256, 0:256]
    rgb = np.full((256, 256, 3), 255, np.uint8)
    rgb[(yy - 80) ** 2 + (xx - 76) ** 2 < 44 ** 2] = (220, 30, 30)  # red disc
    rgb[150:230, 140:220] = (30, 60, 220)  # blue square
    rgb[(yy > 30) & (yy < 110) & (np.abs(xx - 190) < (yy - 30) // 2)] = (30, 160, 60)  # green triangle, point up
    png_write(os.path.join(out, "shapes.png"), rgb)
    g = np.linspace(0, 255, 300)
    photo = np.stack([np.add.outer(np.linspace(0, 200, 200), g * 0.2), np.add.outer(np.zeros(200), g), np.add.outer(np.linspace(255, 0, 200), 0 * g)], -1)
    photo += np.random.default_rng(0).normal(0, 12, photo.shape)
    png_write(os.path.join(out, "odd-300x200.png"), np.clip(photo, 0, 255).astype(np.uint8))  # not a multiple of 32: resized
    script = GDI.replace("%OUT%", os.path.abspath(out))  # passed encoded, so that no quote of it is reinterpreted
    subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", base64.b64encode(script.encode("utf-16-le")).decode()], check=True)
    for name in ("ocr", "page", "screen"):
        png_write(os.path.join(out, f"{name}.png"), png_read(os.path.join(out, f"gdi-{name}.png")))
    for name in ("shapes", "odd-300x200", "ocr", "page", "screen"):
        h, w = png_read(os.path.join(out, f"{name}.png")).shape[:2]
        w2, h2 = target_size(w, h)
        print(f"{name}.png: {w} x {h}, encoded at {w2} x {h2}: {w2 * h2 // 1024} tokens")


def selfcheck():
    """What can be checked without the projector file."""
    import tempfile
    rng = np.random.default_rng(1)
    # PNG: every filter, read back as written; the writer's own file
    d = tempfile.mkdtemp()
    rgb = rng.integers(0, 256, (5, 7, 3), dtype=np.uint8)
    png_write(os.path.join(d, "a.png"), rgb)
    assert np.array_equal(png_read(os.path.join(d, "a.png")), rgb)
    rgba = np.concatenate([rgb, np.full((5, 7, 1), 200, np.uint8)], 2).astype(np.int64)
    def paeth(a, b, c):
        p = a + b - c
        return np.where((np.abs(p - a) <= np.abs(p - b)) & (np.abs(p - a) <= np.abs(p - c)), a, np.where(np.abs(p - b) <= np.abs(p - c), b, c))
    rows, prev = [], np.zeros((7, 4), np.int64)
    for y in range(5):  # encode row y with filter y (0..4)
        cur = rgba[y]
        left = np.vstack([np.zeros((1, 4), np.int64), cur[:-1]])
        upleft = np.vstack([np.zeros((1, 4), np.int64), prev[:-1]])
        pred = [0 * cur, left, prev, (left + prev) // 2, paeth(left, prev, upleft)][y]
        rows.append(bytes([y]) + ((cur - pred) & 255).astype(np.uint8).tobytes())
        prev = cur
    chunk = lambda kind, body: struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
    with open(os.path.join(d, "b.png"), "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 7, 5, 8, 6, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(b"".join(rows))) + chunk(b"IEND", b""))
    assert np.array_equal(png_read(os.path.join(d, "b.png")), rgb)

    # sizes: aligned sides stay, others round half to even, the limits scale both sides by one factor
    assert target_size(256, 256) == (256, 256) and target_size(300, 200) == (288, 192) and target_size(1920, 1080) == (1920, 1088)
    assert target_size(80, 160) == (64, 160)  # 80 / 32 = 2.5 rounds to 2: half to even
    assert target_size(4032, 3024) == (2336, 1760) and target_size(4032, 3024, 64, 16384) == (4032, 3008)
    assert target_size(40, 40) == (96, 96)  # below 8 tokens: scaled up, rounded up
    # resize: a constant picture stays constant; a no-op size is the identity
    flat = np.full((20, 30, 3), 77, np.uint8)
    assert np.array_equal(resize(flat, 64, 32), np.full((32, 64, 3), 77, np.uint8))
    assert np.array_equal(resize(rgb, 7, 5), rgb)

    # patch order: merged token t holds patches (2r, 2c), (2r, 2c+1), (2r+1, 2c), (2r+1, 2c+1), tokens row by row
    r, c = merge_order(4, 6)
    assert r.tolist()[:8] == [0, 0, 1, 1, 0, 0, 1, 1] and c.tolist()[:8] == [0, 1, 0, 1, 2, 3, 2, 3] and (r[12:16].tolist(), c[12:16].tolist()) == ([2, 2, 3, 3], [0, 1, 0, 1])

    # vision rotary: transformers' form (cat(freq_h, freq_w) twice, rotate_half over 72) and ours agree
    v, rows, cols = torch.randn(5, 3, 72), torch.tensor([0, 1, 2, 7, 3]), torch.tensor([4, 0, 9, 1, 3])
    inv = 1.0 / (10000 ** (torch.arange(0, 36, 2, dtype=torch.float) / 36))
    ang = torch.cat([rows[:, None] * inv, cols[:, None] * inv], 1)
    cos, sin = torch.cat([ang, ang], 1).cos()[:, None], torch.cat([ang, ang], 1).sin()[:, None]
    assert torch.allclose(vision_rope(v, rows, cols), v * cos + torch.cat([-v[..., 36:], v[..., :36]], -1) * sin, atol=1e-5)

    # the text model's M-RoPE: a text token at (p, p, p) turns as plain RoPE; frequency i reads axis i mod 3
    q = torch.randn(4, 2, 256)
    p = torch.tensor([0, 3, 17, 2050])
    assert torch.equal(rope(q, p[:, None].expand(4, 3), 1e7), rope(q, p, 1e7))
    t, h, w = torch.tensor([5]), torch.tensor([9]), torch.tensor([12])
    got = rope(q[:1], torch.stack([t, h, w], 1), 1e7)
    for i in range(32):
        th = [5, 9, 12][i % 3] * 1e7 ** (-i / 32)
        assert abs(got[0, 0, i].item() - (q[0, 0, i].item() * math.cos(th) - q[0, 0, i + 32].item() * math.sin(th))) < 1e-4
    print("selfcheck: PNG, sizes, resize, patch order, vision rotary, M-RoPE: all as docs/qwen4-vision.md says")


if __name__ == "__main__":
    commands = {"selfcheck": selfcheck, "images": images, "embed": embed, "rows": rows, "compare": compare, "probs": probs, "backends": backends, "sizes": sizes}
    commands[sys.argv[1]](*sys.argv[2:])
