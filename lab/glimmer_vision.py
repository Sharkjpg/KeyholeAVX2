"""Muse Glimmer 1.5's picture encoder read straight from its file (mmproj-*.gguf): a picture to the rows that the text model reads, on the CPU.

This is the slow reference that the engine's encoder is held against, in 32-bit floats from the weights as the file stores them. The graph is
llama.cpp's (tools/mtmd/models/muse-glimmer.cpp, with build_vit and build_rope_2d of mtmd-graph.cpp and the places that mtmd-subcontext.cpp
gives them), and so is the picture's way to pixels (mtmd-image.cpp). Sizes and settings come from the file's header, so a small made-up encoder
runs through the same code (`selfcheck`).

A picture becomes nx by ny tokens of 28 x 28 pixels, each four patches of 14 x 14, and each token a row of 6,656 numbers:

    size             nx / ny as near to the picture's own shape as whole tokens allow, at most --max-tokens of them; Pillow's Lanczos resize to
                     exactly that size; a pixel is then (v / 255 - 0.5) / 0.5
    a patch          x = (W0 + W1) pixels + P: W0 and W1 are the two moments of a kernel made for films, which a still picture fills alike, and
                     P the learned table of 32 x 32 places, resampled to the picture's patches (bilinear, by the centres). Then LN
    LN(v, w, b)      (v - mean) / sqrt(variance + 1e-5) * w + b
    a block          x = x + out(attention(LN(x))) + b;  x = x + down(gelu(up(LN(x)) + b)) + b, 50 of them
    attention        16 heads of 96 numbers, every matrix with a bias; the first half of a query and of a key is turned by the patch's column,
                     the second by its row (counted from 1 as in llama.cpp, though only how far apart two patches are tells). In every fourth
                     block and in the last a patch sees the whole picture, in the others only its window, 32 x 32 patches counted from the
                     picture's corner
    the end          LN; the four patches of a token side by side, number by number; W2 gelu(W1 gelu(W0 m))

The patches stand window behind window throughout, as in llama.cpp, a window row by row; the tokens row by row.

    python -I lab/glimmer_vision.py selfcheck                              # no model: sizes, windows, turning, GELU, a small encoder two ways
    python -I lab/glimmer_vision.py embed MMPROJ PICTURE.png OUT.npy [--max-tokens N] [--f64] [--like-llama-cpu] [--stages DIR] [--bug NAME] [--threads N]
    python -I lab/glimmer_vision.py compare A.npy B.npy [C.npy ...]        # rows against rows
    python -I lab/glimmer_vision.py rows ROWS.npy NX OUT.bin               # rows as `engine vision --out` writes them, for `engine verify --picture`
    python -I lab/glimmer_vision.py sizes                                  # the tokens that a picture takes
    python -I lab/glimmer_vision.py llama FOLDER MODEL MMPROJ PICTURE.png OUT.npy [--max-tokens N] [--gpu] [--flash] [--stages OUT.npz]   # llama.cpp's own rows of it
    python -I lab/glimmer_vision.py blocks MMPROJ STAGES.npz NX NY         # each block given llama.cpp's own input of it, and its output against llama.cpp's

OUT.npy holds f32 [tokens, 6656]. `--f64` computes in 64 bits: how far the 32-bit rows lie from those is what rounding does. `--like-llama-cpu`
rounds the input of every product to 8 bits and the pixels to 16-bit floats, as llama.cpp's CPU code does: not the model, but what separates
it from llama.cpp's own rows. `--stages DIR` keeps the numbers on the way as DIR/NAME.npy, by the names that `engine vision --stages` asks for.
`--bug swap-axes|no-windows|no-table` makes one deliberate mistake, to show how far off a mistake is. `llama` asks the llama.cpp build in
FOLDER (its mtmd.dll, b13708 or later, which knows this encoder), with the vocabulary of the text model MODEL and none of its weights: on the
CPU, or the card with `--gpu`; `--flash` lets its attention round keys and values to 16 bits, as it does unless told otherwise; `--stages` keeps
every block's output too. By those, `blocks` tells whether a block here is llama.cpp's: rounding one number of 32 another way sends all blocks
behind it apart, so on a whole picture the two never agree closely, and a block by itself does.
"""
import math
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)  # python -I leaves the script's own folder off the path
import nemochonk as base  # noqa: E402  (it sets the threads of the products before numpy comes)
import numpy as np  # noqa: E402
from nemochonk import F32, Q8_0, Weights, layernorm, option, softmax  # noqa: E402
from pixels import compare, lanczos, png_read, png_write, resize, rows  # noqa: E402

PATCH, MERGE = 14, 2  # pixels of a patch's side, patches of a token's
UNIT = PATCH * MERGE
EVERY = 4  # every fourth block sees the whole picture; no setting of the file says it
TURN = 10000.0  # nor this, the base of the turning
CAP = 1024  # tokens of a picture, where nothing else is asked for: llama.cpp's own
QUERIES = 256  # rows whose scores are held at a time


# ---- from a picture to pixels
def target(w, h, most):
    """The tokens across and down of a picture of w by h pixels: of the whole numbers beside each side's own the pair whose shape is nearest
    to the picture's, and of two that are as near the larger, at most `most` tokens (llama.cpp's muse_glimmer_grid_size). A strip thinner than a
    token and longer than `most` of them is cut to those, where llama.cpp goes past the limit."""
    down, across = h / UNIT, w / UNIT
    ratio = across / down
    if down * across > most:
        down = math.sqrt(most / ratio)
        across = down * ratio
    best, off = None, 0.0
    for ny in (math.floor(down), math.ceil(down)):
        for nx in (math.floor(across), math.ceil(across)):
            if ny < 1 or nx < 1 or ny * nx > most:
                continue
            d = abs(ny / nx - h / w)
            if best is None or d < off or (d == off and ny * nx > best[0] * best[1]):
                best, off = (nx, ny), d
    return best or ((1, most) if across < 1 else (most, 1))


def pixels(rgb, most):
    """uint8 [H, W, 3] as f32 [28 ny, 28 nx, 3] from -1 to 1."""
    nx, ny = target(rgb.shape[1], rgb.shape[0], most)
    rgb = resize(rgb, nx * UNIT, ny * UNIT, lanczos)
    return (rgb.astype(np.float32) / np.float32(255) - np.float32(0.5)) / np.float32(0.5)


# ---- places
def windows(gh, gw, side):
    """The patches of a grid of gh rows and gw columns in their order, window behind window: their rows, their columns, and the windows' sizes."""
    at, sizes = [], []
    for top in range(0, gh, side):
        for left in range(0, gw, side):
            some = [(r, c) for r in range(top, min(top + side, gh)) for c in range(left, min(left + side, gw))]
            at += some
            sizes.append(len(some))
    r, c = np.array(at).T
    return r, c, sizes


def resampled(table, gh, gw, r, c):
    """The learned table [side * side, width], row by row, at the patches (r, c) of a grid of gh by gw: bilinear, by the centres of the places."""
    side = math.isqrt(len(table))

    def taps(i, n):
        at = (i + 0.5) * side / n - 0.5
        low = np.floor(at)
        near = lambda v: np.clip(v, 0, side - 1).astype(np.intp)
        return near(low), near(low + 1), np.clip(at - near(low), 0, 1)
    (y0, y1, dy), (x0, x1, dx) = taps(r, gh), taps(c, gw)
    part = lambda y, x, w: table[y * side + x] * w.astype(table.dtype)[:, None]
    return part(y0, x0, (1 - dx) * (1 - dy)) + part(y0, x1, dx * (1 - dy)) + part(y1, x0, (1 - dx) * dy) + part(y1, x1, dx * dy)


def turned(v, r, c):
    """v [patches, heads, head] turned by columns c in its first half and by rows r in its second: numbers 2 i and 2 i + 1 of a half by
    place / 10000^(2 i / half)."""
    half = v.shape[-1] // 2
    step = np.power(TURN, -np.arange(0, half, 2) / half)
    angle = np.concatenate([c[:, None] * step, r[:, None] * step], 1)
    cos, sin = np.cos(angle).astype(v.dtype)[:, None], np.sin(angle).astype(v.dtype)[:, None]
    x, y = v[..., 0::2], v[..., 1::2]
    return np.stack([x * cos - y * sin, x * sin + y * cos], -1).reshape(v.shape)


# ---- GELU, the exact one: v times the share of a normal distribution that lies below v, from a table by four terms of its series, to 1e-13
FINE = 1024  # places of the table for each 1 of v
GRID = np.arange(-8 * FINE, 8 * FINE + 1) / FINE
BELOW = np.array([0.5 * math.erfc(-v / math.sqrt(2)) for v in GRID])
BELL = np.exp(-GRID * GRID / 2) / math.sqrt(2 * math.pi)


def gelu(v):
    w = np.clip(v.astype(np.float64), -8, 8)
    at = np.rint(w * FINE)
    a = at / FINE
    d, i = w - a, at.astype(np.intp) + 8 * FINE
    return (v * (BELOW[i] + BELL[i] * d * (1 + d * ((a * a - 1) * d / 6 - a / 2)))).astype(v.dtype)


# ---- the encoder
class Eye(Weights):
    def __init__(self, path, threads=0, f64=False):
        super().__init__(path, "clip", threads, f64, ("vision.image_mean", "vision.image_std"))

        def m(key):
            return self.meta[f"clip.vision.{key}"]
        assert m("projector_type") == "muse-glimmer-1.5" and (m("patch_size"), m("spatial_merge_size")) == (PATCH, MERGE), "another encoder's file"
        assert m("image_mean") == m("image_std") == [0.5] * 3
        self.blocks, self.width, self.heads, self.out = m("block_count"), m("embedding_length"), m("attention.head_count"), m("projection_dim")
        self.eps, self.window = m("attention.layer_norm_epsilon"), math.isqrt(self.at["v.position_embd.weight"][0][1])
        self.bug = None

    def whole(self, b):
        """Whether the patches of block b see the whole picture."""
        return (b + 1) % EVERY == 0 or b == self.blocks - 1 or self.bug == "no-windows"

    def norm(self, x, name):
        w, b, out = self.vec(name + ".weight"), self.vec(name + ".bias"), np.empty_like(x)

        def some(i, n):
            out[i:n] = layernorm(x[i:n], self.eps) * w + b
        self.side_by_side(some, len(x), 64)
        return out

    def line(self, x, name):
        """The product with a matrix, and its bias."""
        y = self.product(x, name + ".weight")
        y += self.vec(name + ".bias")
        return y

    def attention(self, q, k, v, spans):
        """The values' sums for q, k and v [patches, heads, head], each patch seeing those of its span, spans following one another."""
        out, by = np.empty_like(q), self.F(1 / math.sqrt(q.shape[-1]))
        jobs, first = [], 0
        for n in spans:
            jobs += [(first, first + n, h, i) for h in range(self.heads) for i in range(first, first + n, QUERIES)]
            first += n

        def some(a, _):
            first, end, h, i = jobs[a]
            to = min(i + QUERIES, end)
            out[i:to, h] = np.matmul(softmax(np.matmul(q[i:to, h], k[first:end, h].T) * by), v[first:end, h])
        self.side_by_side(some, len(jobs), 1)
        return out

    def patches(self, img, r, c, note):
        """The patches (r, c) of a picture's pixels as the first block takes them, [patches, width]."""
        gh, gw = img.shape[0] // PATCH, img.shape[1] // PATCH
        x = img.reshape(gh, PATCH, gw, PATCH, 3).transpose(0, 2, 4, 1, 3).reshape(gh * gw, -1).astype(self.F)[r * gw + c]
        if self.like_llama_cpu:
            x = x.astype(np.float16).astype(self.F)
        kernel = sum(self.rows(name).reshape(self.width, -1) for name in ("v.patch_embd.weight", "v.patch_embd.weight.1"))
        y = np.empty((len(x), self.width), self.F)
        self.side_by_side(lambda i, n: np.matmul(x, kernel[i:n].T, out=y[:, i:n]), self.width, 64)
        note("patch", y)
        if self.bug != "no-table":
            y += resampled(self.rows("v.position_embd.weight"), gh, gw, r, c)
        return self.norm(y, "v.pre_ln")

    def block(self, b, x, r, c, spans, note):
        """x [patches, width] becomes block b's output in place."""
        p, n, place = f"v.blk.{b}.", len(x), (c + 1, r + 1) if self.bug == "swap-axes" else (r + 1, c + 1)
        a = self.norm(x, p + "ln1")
        q, k, v = (self.line(a, f"{p}attn_{name}").reshape(n, self.heads, -1) for name in "qkv")
        for name, some in (("q", q), ("k", k), ("v", v)):
            note(name, some.reshape(n, -1))
        q, k = turned(q, *place), turned(k, *place)
        note("qr", q.reshape(n, -1))
        u = self.line(self.attention(q, k, v, [n] if self.whole(b) else spans).reshape(n, -1), p + "attn_out")
        note("att", u)
        x += u
        note("mid", x)
        hidden = self.line(self.norm(x, p + "ln2"), p + "ffn_up")
        self.side_by_side(lambda i, n: hidden.__setitem__(slice(i, n), gelu(hidden[i:n])), n, 16)
        u = self.line(hidden, p + "ffn_down")
        note("ffn", u)
        x += u

    def tokens(self, x, r, c, note):
        """The last block's output [patches, width] as the text model's rows, token by token."""
        y = self.norm(x, "v.post_ln")
        note("normed", y)
        # A token's patches are (0, 0), (0, 1), (1, 0), (1, 1), and number 0 of all four comes first, then number 1.
        at = np.empty((r.max() + 1, c.max() + 1), np.intp)
        at[r, c] = np.arange(len(x))
        four = at.reshape(len(at) // 2, 2, -1, 2).transpose(0, 2, 1, 3).reshape(-1, 4)
        e = y[four].transpose(0, 2, 1).reshape(len(four), -1)
        note("merged", e)
        for i, name in enumerate(("fc0", "fc1", "rows")):
            e = self.product(e, f"mm.{i}.weight")
            note(name, e)
            e = gelu(e) if i < 2 else e
        return e

    def encode(self, img, note=lambda name, v: None):
        """f32 [28 ny, 28 nx, 3] to [ny * nx, out]."""
        note("pixels", img)
        r, c, spans = windows(img.shape[0] // PATCH, img.shape[1] // PATCH, self.window)
        x = self.patches(img, r, c, note)
        note("pre", x)
        for b in range(self.blocks):
            self.block(b, x, r, c, spans, (lambda name, v: note(name + "0", v)) if b == 0 else (lambda name, v: None))
            note(f"block_{b}", x)
        return self.tokens(x, r, c, note)


def embed(mmproj, picture, out, *opts):
    with Eye(mmproj, int(option(opts, "--threads", 0)), "--f64" in opts) as m:
        m.like_llama_cpu, m.bug = "--like-llama-cpu" in opts, option(opts, "--bug")
        assert m.bug in (None, "swap-axes", "no-windows", "no-table"), "no such mistake"
        stages = option(opts, "--stages")
        if stages:
            os.makedirs(stages, exist_ok=True)
        rgb = png_read(picture)
        img = pixels(rgb, int(option(opts, "--max-tokens", CAP)))
        e = m.encode(img, (lambda name, v: np.save(os.path.join(stages, name + ".npy"), v.astype(np.float32))) if stages else (lambda name, v: None))
        m.lap("all")
        np.save(out, e.astype(np.float32))
        ny, nx = img.shape[0] // UNIT, img.shape[1] // UNIT
        print(f"{picture}: {rgb.shape[1]} x {rgb.shape[0]} to {img.shape[1]} x {img.shape[0]}, {nx} x {ny} tokens in {m.seconds['all']:.0f} s -> {out}")


def llama(folder, model, mmproj, picture, out, *opts):
    """The rows that llama.cpp gives the text model, through the bridge of lab/qwen4_vision_llama.py."""
    import ctypes as C
    import qwen4_vision_llama as bridge
    bridge.LLAMA = os.path.abspath(folder)
    os.add_dll_directory(bridge.LLAMA)
    ggml, seen = C.CDLL(os.path.join(bridge.LLAMA, "ggml-base.dll")), {}
    ggml.ggml_get_name.argtypes, ggml.ggml_get_name.restype = [C.c_void_p], C.c_char_p
    ggml.ggml_nbytes.argtypes, ggml.ggml_nbytes.restype = [C.c_void_p], C.c_size_t
    ggml.ggml_backend_tensor_get.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_size_t]
    named = {"pre_ln": "pre", "encoder_out": "merged", "projected": "rows"}

    def watch(tensor, ask, _):  # llama.cpp asks of each tensor whether it is wanted, and shows it once it is computed
        name = ggml.ggml_get_name(tensor).decode()
        if name not in named and not name.startswith("layer_out-"):
            return not ask
        if not ask:
            kept = np.empty(ggml.ggml_nbytes(tensor) // 4, np.float32)
            ggml.ggml_backend_tensor_get(tensor, kept.ctypes.data, 0, kept.nbytes)
            seen[named.get(name, name.replace("layer_out-", "block_"))] = kept
        return True
    call = C.CFUNCTYPE(C.c_bool, C.c_void_p, C.c_bool, C.c_void_p)(watch)
    stages = option(opts, "--stages")
    more = {"cb_eval": C.cast(call, C.c_void_p)} if stages else {}
    mtmd, ctx = bridge.context("--gpu" not in opts, os.path.abspath(mmproj), os.path.abspath(model), flash_attn_type=int("--flash" in opts), image_max_tokens=int(option(opts, "--max-tokens", CAP)), **more)
    parts = bridge.chunks(mtmd, ctx, png_read(picture), "<__media__>")
    print("around the picture:", [p[1] for p in parts if p[0] == "text"], "; positions of its own:", mtmd.mtmd_decode_use_mrope(ctx))
    (_, chunk, n), = [p for p in parts if p[0] == "image"]
    assert mtmd.mtmd_encode_chunk(ctx, chunk) == 0
    e = np.ctypeslib.as_array(mtmd.mtmd_get_output_embd(ctx), shape=(n * base.header(mmproj)[0]["clip.vision.projection_dim"],)).reshape(n, -1).copy()
    np.save(out, e)
    if stages:
        np.savez(stages, **{name: v.reshape(n if name in ("merged", "rows") else 4 * n, -1) for name, v in seen.items()})
    print(f"{picture}: {n} rows of llama.cpp's -> {out}")


def blocks(mmproj, stages, nx, ny):
    """Each block, with llama.cpp's roundings, on llama.cpp's input of it. Beside blocks of either kind: the same with the other kind's sight."""
    z, none = np.load(stages), lambda name, v: None

    def off(a, b):
        r = np.linalg.norm(a.astype(np.float64) - b, axis=1) / np.linalg.norm(b.astype(np.float64), axis=1)
        return f"median {np.median(r):.1e}, a quarter under {np.quantile(r, 0.25):.1e}, most {r.max():.1e}"
    with Eye(mmproj) as m:
        m.like_llama_cpu = True
        r, c, spans = windows(int(ny) * MERGE, int(nx) * MERGE, m.window)
        print(f"windows of {spans} patches; how far what a block adds to a patch lies from what llama.cpp's does, as a share of it")
        for b in range(m.blocks):
            before = z["pre"] if b == 0 else z[f"block_{b - 1}"]
            x, sees = before.copy(), "the whole picture" if m.whole(b) else "its window"
            m.block(b, x, r, c, spans, none)
            print(f"  block {b:2}, a patch sees {sees:17}: {off(x - before, z[f'block_{b}'] - before)}", flush=True)
            if len(spans) > 1 and b in (0, EVERY - 1, m.blocks - 1):
                x, m.whole = before.copy(), lambda _, kept=m.whole(b): not kept
                m.block(b, x, r, c, spans, none)
                del m.whole
                print(f"            the other way about: {off(x - before, z[f'block_{b}'] - before)}")
        print(f"  the tokens' rows: {off(m.tokens(z[f'block_{m.blocks - 1}'].copy(), r, c, none), z['rows'])}")


def sizes():
    """What a picture takes, at llama.cpp's own limit and at the most that it can be asked for."""
    for name, w, h in [("screenshot 1920 x 1080", 1920, 1080), ("screenshot 2560 x 1440", 2560, 1440), ("window 1280 x 800", 1280, 800),
                       ("phone photo 4032 x 3024", 4032, 3024), ("page, A4 at 150 dpi 1240 x 1754", 1240, 1754), ("224 x 224", 224, 224), ("icon 64 x 64", 64, 64), ("strip 3000 x 20", 3000, 20)]:
        cells = []
        for most in (1024, 1536, 4096):
            nx, ny = target(w, h, most)
            cells.append(f"{nx * UNIT} x {ny * UNIT}, {nx} x {ny} = {nx * ny}")
        print(f"{name:32} at most 1,024: {cells[0]:28} 1,536: {cells[1]:28} 4,096: {cells[2]}")


# ---- without the file
def tiny(path, seed=1, blocks=5, side=4, out=96):
    """Writes a small random encoder of this kind: width 64 in 4 heads, 128 hidden numbers, windows of `side` patches."""
    made, W, wide = base.Made(seed), 64, 128
    some = lambda *shape: made.r.normal(0, 0.2, shape)
    for i, (rows_, cols) in enumerate([(64, 4 * W), (64, 64), (out, 64)]):
        made.matrix(f"mm.{i}.weight", Q8_0, (cols, rows_), 1)
    for b in range(blocks):
        p = f"v.blk.{b}."
        for name, dims in (("attn_k", (W, W)), ("attn_out", (W, W)), ("attn_q", (W, W)), ("attn_v", (W, W)), ("ffn_up", (W, wide)), ("ffn_down", (wide, W))):
            made.plain(p + name + ".bias", some(dims[1]))
            made.matrix(p + name + ".weight", Q8_0, dims, 2 if name in ("attn_k", "attn_q") else 1)
        for name in ("ln1", "ln2"):
            made.plain(p + name + ".bias", some(W))
            made.plain(p + name + ".weight", 1 + some(W))
    for name in ("v.post_ln", "v.pre_ln"):
        made.plain(name + ".bias", some(W))
        made.plain(name + ".weight", 1 + some(W))
    made.plain("v.patch_embd.weight", some(W, 3, PATCH, PATCH) / 10)
    made.plain("v.patch_embd.weight.1", some(W, 3, PATCH, PATCH) / 10)
    made.plain("v.position_embd.weight", some(side * side, W))
    settings = {"projector_type": "muse-glimmer-1.5", "block_count": blocks, "embedding_length": W, "feed_forward_length": wide, "attention.head_count": 4,
                "attention.layer_norm_epsilon": 1e-5, "projection_dim": out, "patch_size": PATCH, "spatial_merge_size": MERGE, "image_size": side * UNIT,
                "image_mean": [0.5] * 3, "image_std": [0.5] * 3}
    return made.write(path, {"general.architecture": "clip", **{f"clip.vision.{k}": v for k, v in settings.items()}})


def selfcheck():
    # Sizes: the shape nearest to the picture's, the larger of two that are as near, never more tokens than asked for.
    assert target(56, 28, 1024) == (2, 1) and target(224, 224, 1024) == (8, 8) and target(1, 1, 1024) == (1, 1) and target(1280, 800, 4096) == (45, 28)
    for w, h, most in [(1920, 1080, 1024), (1920, 1080, 4096), (3000, 20, 1024), (20, 3000, 16), (4032, 3024, 1536), (31, 977, 7)]:
        nx, ny = target(w, h, most)
        assert nx >= 1 and ny >= 1 and nx * ny <= most, (w, h, most, nx, ny)
    assert target(20, 3000, 16) == (1, 16) and target(90_000, 30, 1024) == (1024, 1) and target(20, 3000, 1024) == (1, 108)
    # Windows: every patch once, and each with those of its own square alone.
    r, c, spans = windows(10, 6, 4)
    assert sorted(zip(r, c)) == [(i, j) for i in range(10) for j in range(6)] and spans == [16, 8, 16, 8, 8, 4]
    at = np.repeat(np.arange(6), spans)
    assert all(len({(a // 4, b // 4) for a, b in zip(r[at == i], c[at == i])}) == 1 for i in range(6))
    # The table at its own size is itself, and at twice that its corners stay corners.
    table = np.random.default_rng(1).normal(size=(16, 5))
    r, c, _ = windows(4, 4, 4)
    assert np.array_equal(resampled(table, 4, 4, r, c), table)
    r, c, _ = windows(8, 8, 8)
    twice = resampled(table, 8, 8, r, c)
    assert np.allclose(twice[[0, 7, 56, 63]], table[[0, 3, 12, 15]]) and np.allclose(twice[1], 0.75 * table[0] + 0.25 * table[1])
    # Turning by both places at once leaves the products of queries and keys to the difference of their places.
    q, k = np.random.default_rng(2).normal(size=(2, 1, 1, 24))
    one = lambda v, r, c: turned(v, np.array([r]), np.array([c]))[0, 0]
    assert np.isclose(one(q, 5, 9) @ one(k, 2, 4), one(q, 10, 12) @ one(k, 7, 7)) and not np.isclose(one(q, 5, 9) @ one(k, 2, 4), one(q, 9, 5) @ one(k, 4, 2))
    # GELU against the C library's.
    v = np.concatenate([np.linspace(-12, 12, 40_001), [0.0, -0.0, 1e-9]])
    far = np.abs(gelu(v) - np.array([x * 0.5 * math.erfc(-x / math.sqrt(2)) for x in v])).max()
    assert far < 1e-13, far
    with tempfile.TemporaryDirectory() as folder:
        path, picture = os.path.join(folder, "tiny.gguf"), os.path.join(folder, "a.png")
        tiny(path)
        yy, xx = np.mgrid[0:300, 0:420]
        rgb = np.stack([(yy * 3 + xx) % 256, (yy ^ xx) % 256, (yy * xx // 97) % 256], -1).astype(np.uint8)
        png_write(picture, rgb)
        img = pixels(png_read(picture), 60)
        assert img.shape == (6 * UNIT, 9 * UNIT, 3) and img.min() >= -1 and img.max() <= 1
        with Eye(path, 2) as m, Eye(path, 2, f64=True) as exact:
            into = lambda to: lambda name, v: to.__setitem__(name, v.copy())  # the encoder goes on in the same memory
            kept, changed, bugs = {}, {}, {}
            e, best = m.encode(img, into(kept)), exact.encode(img)
            off = np.linalg.norm(e - best) / np.linalg.norm(best)
            assert e.shape == (54, 96) and off < 2e-6, off
            assert [m.whole(b) for b in range(5)] == [False, False, False, True, True]
            # A window's patches hear nothing of another window before the first block that sees all.
            other = img.copy()
            other[:, 4 * PATCH:] = 0.25
            m.encode(other, into(changed))
            first = slice(0, 16)
            assert np.array_equal(kept["block_2"][first], changed["block_2"][first]) and not np.array_equal(kept["block_3"][first], changed["block_3"][first])
            for m.bug in ("swap-axes", "no-windows", "no-table"):
                bugs[m.bug] = np.linalg.norm(m.encode(img) - best) / np.linalg.norm(best)
            assert min(bugs.values()) > 0.1, bugs
        print(f"small encoder, 9 x 6 tokens: 32 bits are {off:.1e} from 64; with a mistake: {', '.join(f'{k} {v:.1e}' for k, v in bugs.items())}")
    print("selfcheck: sizes, windows, the table, turning, GELU, a small encoder: all right")


if __name__ == "__main__":
    commands = {"selfcheck": selfcheck, "embed": embed, "compare": compare, "rows": rows, "sizes": sizes, "llama": llama, "blocks": blocks}
    if sys.argv[1:2] and sys.argv[1] in commands:
        commands[sys.argv[1]](*sys.argv[2:])
    else:
        sys.exit(__doc__)
