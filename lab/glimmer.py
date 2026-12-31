"""Muse Glimmer 1.5 30B (the architecture muse-glimmer) read straight from its GGUF files: exact inference on the CPU.

This is the slow reference that the engine is held against: the whole model in 32-bit floats, from the weights as the
file stores them. The graph is llama.cpp's (src/models/muse-glimmer.cpp). Shapes and settings come from the header, so a
small made-up model of the same architecture runs through the same code (`selfcheck` makes some).

A token is one stream x of 6,656 numbers, at first its row of the embedding, normed. A dense model: every block uses all
of its weights for every token.

    RMS(v, e)        v / sqrt(mean of v^2 + e)
    a block          a = RMS(x, 1e-5) * w1;  x = x + RMS(attention(a), 1e-8) * w2
                     f = RMS(x, 1e-5) * w3;  x = x + RMS(down(silu(gate(f)) * up(f)), 1e-8) * w4
    attention(a)     32 queries q and 2 keys k and values v of 128 numbers, each query and key normed by itself (the file's weights
                     hold the factor 3.87 of the queries); queries 0 to 15 read the first key and value of a position, 16 to 31 the
                     second. Three blocks of four are local: they turn q and k by their position and see the last 2,048 positions,
                     the own one among them. Every fourth is global: no turning, and it sees all. out = o(sigmoid(g(a)) * sum of
                     softmax(q k / sqrt(128)) v)
    the end          logits = 20 tanh(0.196 * output(RMS(x, 1e-5) * w) / 20)

All positions of a text go through a block together, one block after the other. A product decodes its weights a piece at a
time, side by side in threads; the same command gives the same bits, whatever the number of threads. `run` stops between two
blocks when its seconds are over, and the same command goes on from what STATE_DIR holds, until it says done.

    python -I lab/glimmer.py selfcheck                                      # no model: small models, in batches and token by token
    python -I lab/glimmer.py run MODEL TOKENS STATE_DIR SECONDS [--logits all|last|0,7,100-120] [--tensors all|3,4,7]
                                 [--f64] [--threads N] [--rows ROWS --at N]
    python -I lab/glimmer.py compare STATE_DIR RESULTS.gguf                 # a pass against llama.cpp's logits
    python -I lab/glimmer.py check STATE_DIR OUT.bin                        # a pass as one file for the engine to reproduce
    python -I lab/glimmer.py like MODEL OUT.gguf                            # a small made-up model with MODEL's tokens, for llama.cpp
    python -I lab/glimmer.py tokens RESULTS.gguf OUT.bin                    # the tokens that llama-results made of its text
    python -I lab/glimmer.py text MODEL TOKENS                              # the tokens as text
    python -I lab/glimmer.py guess MODEL DRAFT STATE_DIR [ROWS]             # what the draft model guesses behind a finished pass (--tensors all) without its last token

TOKENS is a JSON list or a .bin of u32, as the engine reads a prompt. `--rows` puts a picture's rows, f32 [places, width] as the vision
part leaves them, in the place of the embeddings from position N on. RESULTS.gguf is what `llama-results -m MODEL -p TEXT -o RESULTS.gguf
-fa off -ctk f32 -ctv f32` writes. A finished STATE_DIR holds, little-endian and f32 unless said:

    run.json              the setting: the model's file name, the tokens; the seconds by part
    head.npz              nll [T], total [T], top_ids and top_logits [T, 8], as lab/nemochonk.py has them
    logits.npy            [positions asked for, vocabulary], and logits-positions.npy, their places in the text
    final.npy             [T, 6656] what the output matrix takes
    kv-NN.npz             the block's keys (turned, where it is local) and values [T, 2, 128]
    tensors-NN.npz        for the blocks named by --tensors, every inner tensor by name (`block` lists them)
"""
import json
import math
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)  # python -I leaves the script's own folder off the path
import nemochonk as base  # noqa: E402  (it sets the threads of the products before numpy comes)
import numpy as np  # noqa: E402
from gguf_bytes import header  # noqa: E402
from nemochonk import BF16, F32, Q8_0, Weights, option, places, read_tokens, rms, sigmoid, silu, softmax, store, store_json  # noqa: E402

ARCH = "muse-glimmer"
POST = 1e-8  # the norms behind attention and feed-forward; no setting of the file says it
ROWS = 256  # positions whose scores are held at a time


class Model(Weights):
    def __init__(self, path, threads=0, f64=False):
        super().__init__(path, ARCH, threads, f64, ("attention.sliding_window_pattern",))

        def m(key):
            return self.meta[f"{ARCH}.{key}"]
        self.blocks, self.width, self.wide = m("block_count"), m("embedding_length"), m("feed_forward_length")
        self.queries, self.keys, self.head = m("attention.head_count"), m("attention.head_count_kv"), m("attention.key_length")
        self.window, pattern = m("attention.sliding_window"), m("attention.sliding_window_pattern")
        self.windowed = pattern if isinstance(pattern, list) else [(b + 1) % pattern != 0 for b in range(self.blocks)]
        self.eps, self.turn = m("attention.layer_norm_rms_epsilon"), m("rope.freq_base")
        self.scale, self.cap = m("logit_scale"), m("final_logit_softcapping")
        assert m("attention.value_length") == self.head and self.queries % self.keys == 0 and len(self.windowed) == self.blocks

    def embed(self, tokens):
        """[T, width]: each token's row of the embedding, not yet normed."""
        e = {t: self.rows("token_embd.weight", t, 1) for t in set(tokens)}
        return np.concatenate([e[t] for t in tokens])

    def turned(self, v, first):
        """v [T, heads, head] turned by its positions, from `first` on: numbers 2 i and 2 i + 1 by position / base^(2 i / head)."""
        angle = np.arange(first, first + len(v))[:, None] * np.power(self.turn, -np.arange(0, self.head, 2) / self.head)
        c, s = np.cos(angle).astype(v.dtype)[:, None], np.sin(angle).astype(v.dtype)[:, None]
        x, y = v[..., 0::2], v[..., 1::2]
        return np.stack([x * c - y * s, x * s + y * c], -1).reshape(v.shape)

    def block(self, b, x, state, keep=None):
        """x [T, width], the block's input, becomes its output in place. `state` is (keys, values) [positions, keys, head] of the text so far, or
        None, and the new one is returned. `keep` takes the inner tensors."""
        T, p, first = len(x), f"blk.{b}.", 0 if state is None else len(state[0])
        note = (lambda name, v: None) if keep is None else (lambda name, v: keep.__setitem__(name, np.array(v)))
        note("input", x)
        a = rms(x, self.eps) * self.vec(p + "attn_norm.weight")
        q, k, v = (self.product(a, f"{p}attn_{n}.weight").reshape(T, -1, self.head) for n in "qkv")
        gate = self.product(a, p + "attn_gate.weight")
        self.lap("attention's products")
        q, k = rms(q, self.eps) * self.vec(p + "attn_q_norm.weight"), rms(k, self.eps) * self.vec(p + "attn_k_norm.weight")
        if self.windowed[b]:
            q, k = self.turned(q, first), self.turned(k, first)
        for name, some in (("a", a), ("q", q), ("k", k), ("v", v), ("gate", gate)):
            note(name, some)
        if state is not None:
            k, v = np.concatenate([state[0], k]), np.concatenate([state[1], v])
        state, share, S = (k, v), self.queries // self.keys, len(k)
        out = np.empty_like(q)

        def some_rows(i, n):  # rows i..n-1 of every head
            behind = np.arange(first + i, first + n)[:, None] - np.arange(S)
            hidden = (behind < 0) | (behind >= self.window if self.windowed[b] else False)
            for g in range(self.keys):
                score = np.matmul(q[i:n, g * share:(g + 1) * share].transpose(1, 0, 2), k[:, g].T) * self.F(1 / math.sqrt(self.head))
                score[:, hidden] = -np.inf
                out[i:n, g * share:(g + 1) * share] = np.matmul(softmax(score), v[:, g]).transpose(1, 0, 2)
        self.side_by_side(some_rows, T, ROWS)
        note("sums", out)
        self.lap("attention")
        r = self.product(sigmoid(gate) * out.reshape(T, -1), p + "attn_output.weight")
        note("attention", r)
        x += rms(r, POST) * self.vec(p + "post_attention_norm.weight")
        note("middle", x)
        f = rms(x, self.eps) * self.vec(p + "ffn_norm.weight")
        note("f", f)
        h = silu(self.product(f, p + "ffn_gate.weight")) * self.product(f, p + "ffn_up.weight")
        note("hidden", h)
        r = self.product(h, p + "ffn_down.weight")
        note("feed", r)
        x += rms(r, POST) * self.vec(p + "post_ffw_norm.weight")
        self.lap("feed-forward")
        return state

    def final(self, x):
        return rms(x, self.eps) * self.vec("output_norm.weight")

    def ends(self, y):
        return np.tanh(y * self.F(self.scale) / self.F(self.cap)) * self.F(self.cap)


# ---- a pass over a text, in jobs
def run(model_path, tokens_path, state_dir, seconds=100, *opts):
    """One resumable pass over the tokens of a file; see the top of this file."""
    t0, seconds, tokens = time.time(), float(seconds), read_tokens(tokens_path)
    rows, at = option(opts, "--rows"), int(option(opts, "--at", 0))
    os.makedirs(state_dir, exist_ok=True)
    with Model(model_path, int(option(opts, "--threads", 0)), "--f64" in opts) as m:
        setting = {"model": os.path.basename(model_path), "f64": "--f64" in opts, "text": tokens, "first": 0, "rows": rows and [at, os.path.basename(rows)]}
        info, info_path = {**setting, "blocks": m.blocks, "seconds": {}, "read_gb": 0, "wall": 0, "done": False}, os.path.join(state_dir, "run.json")
        if os.path.exists(info_path):
            info = base.load_json(info_path)
            assert base.agree(info, setting), f"{state_dir} holds another pass"
            if info["done"]:
                return print(f"done before: {state_dir}")
        store_json(info_path, info)
        show = places(option(opts, "--tensors"), m.blocks - 1) if "--tensors" in opts else []
        kept = {int(f[7:9]): os.path.join(state_dir, f) for f in os.listdir(state_dir) if f.startswith("stream-") and f.endswith(".npy")}
        begun = done = max(kept, default=0)  # blocks finished; the stream after them is kept, for the next job
        if done:
            x = np.load(kept[done])
        else:
            x = m.embed(tokens)
            if rows:
                put = base.picture_rows(rows, m.width)
                x[at:at + len(put)] = put
            x = rms(x, m.eps)
        m.lap("embedding")
        longest = 0.0
        while done < m.blocks and (done == begun or time.time() - t0 + 1.3 * longest < seconds):  # one block a job at the least
            t1, keep = time.time(), {} if done in show else None
            k, v = m.block(done, x, None, keep)
            store(os.path.join(state_dir, f"kv-{done:02d}.npz"), np.savez, k=k, v=v)
            if keep is not None:
                store(os.path.join(state_dir, f"tensors-{done:02d}.npz"), np.savez, **keep)
            done += 1
            m.lap("writing the state")
            longest = max(longest, time.time() - t1)
        if done > begun:
            store(os.path.join(state_dir, f"stream-{done:02d}.npy"), np.save, x)
            if begun in kept:
                os.remove(kept[begun])
        info["done"] = done == m.blocks
        if info["done"]:
            T, f, ask = len(tokens), m.final(x), places(option(opts, "--logits", "last"), len(tokens) - 1)
            out = m.judge(f, tokens[1:] + [-1], ask)
            nll = np.concatenate([[np.nan], out["nll"][:-1]])  # of each token, by the position before it
            store(os.path.join(state_dir, "head.npz"), np.savez, nll=nll, total=out["total"], top_ids=out["top_ids"].astype(np.int32), top_logits=out["top_logits"])
            store(os.path.join(state_dir, "logits.npy"), np.save, out["logits"])
            store(os.path.join(state_dir, "logits-positions.npy"), np.save, np.array(ask, np.int64))
            store(os.path.join(state_dir, "final.npy"), np.save, f)
            os.remove(os.path.join(state_dir, f"stream-{done:02d}.npy"))
        base.book(info, m, t0)
        store_json(info_path, info)
        if not info["done"]:
            return print(f"stopped after {done} of {m.blocks} blocks and {time.time() - t0:.0f} s: run again to go on", flush=True)
    known, top = nll[np.isfinite(nll)], out["top_ids"][:, 0]
    print(f"done: {T} positions in {info['wall']:.0f} s of all jobs, {info['read_gb']:.1f} GB read. By part: {base.by_part(info)}")
    if len(known):
        print(f"mean negative log-likelihood of {len(known)} tokens: {known.mean():.4f} nats (perplexity {math.exp(known.mean()):.2f}); "
              f"the likeliest token was the right one {np.count_nonzero(top[:-1] == np.array(tokens[1:]))} times of {T - 1}")


def check(state_dir, out_path):
    """A finished pass (--tensors all --logits all) as one file for the engine to reproduce. Little-endian, in this order:

        u32 [8]              blocks B, tokens T, width d, vocabulary V, and four that are 0
        u32 [T]              the tokens
        f32 [T][B][d]        every block's input
        f32 [T][V]           the natural log-softmax of the logits"""
    info = base.load_json(os.path.join(state_dir, "run.json"))
    rows = []
    for b in range(info["blocks"]):
        with np.load(os.path.join(state_dir, f"tensors-{b:02d}.npz")) as f:
            rows.append(f["input"])
    x, y = np.stack(rows, 1), np.load(os.path.join(state_dir, "logits.npy")).astype(np.float64)
    assert len(y) == len(x) == len(info["text"]), "a pass with the logits of all its positions"
    y -= y.max(1, keepdims=True)
    y -= np.log(np.exp(y).sum(1, keepdims=True))
    counts = [x.shape[1], len(x), x.shape[2], y.shape[1], 0, 0, 0, 0]
    with open(out_path, "wb") as f:
        for a in (np.array(counts, "<u4"), np.array(info["text"], "<u4"), x.astype("<f4"), y.astype("<f4")):
            a.tofile(f)
    print(f"{out_path}: {os.path.getsize(out_path):,} bytes; blocks, tokens, width, vocabulary: {counts[:4]}")


class Draft(Weights):
    """The draft model, DFlash-2 (llama.cpp's src/models/dflash.cpp and dflash2.cpp): five blocks that guess the tokens behind the last one, all at once."""

    def __init__(self, path, threads=0, f64=False):
        super().__init__(path, "dflash", threads, f64, ("target_layers", "attention.sliding_window_pattern"))

        def m(key):
            return self.meta[f"dflash.{key}"]
        self.blocks, self.width, self.queries, self.keys, self.head = m("block_count"), m("embedding_length"), m("attention.head_count"), m("attention.head_count_kv"), m("attention.key_length")
        self.eps, self.turn, self.window, self.taps = m("attention.layer_norm_rms_epsilon"), m("rope.freq_base"), m("attention.sliding_window"), m("target_layers")
        self.group, self.rank, self.top, self.size = m("conv_group_size"), m("selector_rank"), m("selector_top_k"), m("block_size")
        self.mask = self.meta["tokenizer.ggml.mask_token_id"]

    def turned(self, v, first):
        """Number i turned with number i + head / 2, by position / base^(2 i / head)."""
        half = self.head // 2
        angle = np.arange(first, first + len(v))[:, None] * np.power(self.turn, -np.arange(half) / half)
        c, s = np.cos(angle).astype(v.dtype)[:, None], np.sin(angle).astype(v.dtype)[:, None]
        x, y = v[..., :half], v[..., half:]
        return np.concatenate([x * c - y * s, x * s + y * c], -1)

    def key(self, b, a, first):
        T, p = len(a), f"blk.{b}."
        k, v = (self.product(a, f"{p}attn_{n}.weight").reshape(T, self.keys, self.head) for n in "kv")
        return self.turned(rms(k, self.eps) * self.vec(p + "attn_k_norm.weight"), first), v

    def fold(self, x, made, base, side):
        """The convolution over two rows: weights of the file, and those that the row itself made for each group of numbers."""
        T, groups = len(x), self.width // self.group
        made = np.repeat(made.reshape(T, 2, 2, groups)[:, side], self.group, axis=2)  # [T, tap, width]
        w = made + self.rows(base, 0, 4).reshape(2, 2, self.width)[side]
        return w[:, 0] * x + w[:, 1] * np.concatenate([np.zeros_like(x[:1]), x[:-1]])

    def guess(self, features, noise, output):
        """features [N, taps * width], the main model's inputs of the blocks `taps`; noise [rows, width], the embedding of the last token and of the masks.
        Returns the normed output rows and their sums by the main model's output matrix."""
        N, x, share = len(features), noise.copy(), self.queries // self.keys
        g = rms(self.product(features, "fc.weight"), self.eps) * self.vec("enc.output_norm.weight")
        for b in range(self.blocks):
            p = f"blk.{b}."
            ck, cv = self.key(b, g, 0)
            a = rms(x, self.eps) * self.vec(p + "attn_norm.weight")
            made = self.product(a, p + "attn_conv_proj.weight")
            a = self.fold(a, made, p + "attn_conv_base", 0)
            q = self.product(a, p + "attn_q.weight").reshape(len(x), self.queries, self.head)
            q = self.turned(rms(q, self.eps) * self.vec(p + "attn_q_norm.weight"), N)
            k, v = self.key(b, a, N)
            k, v = np.concatenate([ck, k]), np.concatenate([cv, v])
            hidden = np.arange(N, N + len(x))[:, None] - np.arange(len(k)) >= self.window
            out = np.empty_like(q)
            for i in range(self.keys):
                some = slice(i * share, (i + 1) * share)
                score = np.matmul(q[:, some].transpose(1, 0, 2), k[:, i].T) * self.F(1 / math.sqrt(self.head))
                score[:, hidden] = -np.inf
                out[:, some] = np.matmul(softmax(score), v[:, i]).transpose(1, 0, 2)
            x += self.fold(self.product(out.reshape(len(x), -1), p + "attn_output.weight"), made, p + "attn_conv_base", 1)
            f = rms(x, self.eps) * self.vec(p + "ffn_norm.weight")
            made = self.product(f, p + "ffn_conv_proj.weight")
            f = self.fold(f, made, p + "ffn_conv_base", 0)
            h = silu(self.product(f, p + "ffn_gate.weight")) * self.product(f, p + "ffn_up.weight")
            x += self.fold(self.product(h, p + "ffn_down.weight"), made, p + "ffn_conv_base", 1)
        e = rms(x, self.eps) * self.vec("output_norm.weight")
        return e, output(e)

    def walk(self, last, e, sums):
        gate, before, tokens, sure = self.product(e, "selector_hidden.weight"), last, [], []
        for t in range(1, len(e)):
            some = np.lexsort((np.arange(sums.shape[1]), -sums[t]))[:self.top]
            by = self.rows("selector_predecessor.weight", before, 1)[0] * gate[t]
            score = sums[t, some] + np.array([self.rows("selector_successor.weight", int(c), 1)[0] @ by for c in some])
            best = int(score.argmax())
            before = int(some[best])
            tokens.append(before)
            sure.append(float(1 / np.exp(score - score[best]).sum()))
        return tokens, sure


def guess(model_path, draft_path, state_dir, rows=0):
    text = base.load_json(os.path.join(state_dir, "run.json"))["text"]
    with Model(model_path) as m, Draft(draft_path) as d:
        taken = []
        for b in d.taps:
            with np.load(os.path.join(state_dir, f"tensors-{b:02d}.npz")) as f:
                taken.append(f["input"][:-1])
        rows = int(rows) or d.size
        noise = np.concatenate([m.rows("token_embd.weight", t, 1) for t in [text[-1]] + [d.mask] * (rows - 1)])
        e, sums = d.guess(np.concatenate(taken, 1), noise, lambda e: m.product(e, "output.weight"))
        tokens, sure = d.walk(text[-1], e, sums)
    print("guessed", tokens)
    print("sure", [round(s, 3) for s in sure])


# ---- small made-up models
def tiny(path, seed=1, blocks=8, types=(Q8_0,), window=16, vocab=64, edge=Q8_0, more=(b"", 0)):
    """Writes a small random model of this architecture: width 256, 4 queries and 2 keys of 64, a feed-forward of 512, every fourth block
    global. `types` are its matrices' packings in turn, `edge` the embedding's and the output matrix's."""
    made = base.Made(seed)
    W, Q, K, D, wide, n = 256, 4, 2, 64, 512, 0
    made.matrix("token_embd.weight", edge, (W, vocab), math.sqrt(W))
    made.matrix("output.weight", edge, (W, vocab), 12)
    made.norm("output_norm", W)
    for b in range(blocks):
        p = f"blk.{b}."
        for name in ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"):
            made.norm(p + name, W)
        made.plain(p + "attn_q_norm.weight", np.full(D, 3.87))
        made.plain(p + "attn_k_norm.weight", np.ones(D))
        for name, dims, gain in (("attn_q", (W, Q * D), 1), ("attn_k", (W, K * D), 1), ("attn_v", (W, K * D), 1), ("attn_gate", (W, Q * D), 2),
                                 ("attn_output", (Q * D, W), 1), ("ffn_gate", (W, wide), 2), ("ffn_up", (W, wide), 1), ("ffn_down", (wide, W), 1)):
            made.matrix(f"{p}{name}.weight", types[n % len(types)], dims, gain)
            n += 1
    settings = {"block_count": blocks, "context_length": 4096, "embedding_length": W, "feed_forward_length": wide, "attention.head_count": Q, "attention.head_count_kv": K,
                "rope.freq_base": 500000.0, "attention.layer_norm_rms_epsilon": 1e-5, "attention.key_length": D, "attention.value_length": D,
                "final_logit_softcapping": 20.0, "logit_scale": 0.1961161345243454, "attention.sliding_window": window,
                "attention.sliding_window_pattern": [(b + 1) % 4 != 0 for b in range(blocks)]}
    return made.write(path, {"general.architecture": ARCH, **{f"{ARCH}.{k}": v for k, v in settings.items()}}, more=more)


def tokenizer_of(path):
    """A file's settings of its tokenizer, their bytes as they stand and their number."""
    from gguf_bytes import SCALARS, read, string
    import struct

    def skip(f, t):
        if t == 9:
            inner, n = read(f, "<I"), read(f, "<Q")
            for _ in range(n):
                skip(f, inner)
        else:
            f.seek(read(f, "<Q") if t == 8 else struct.calcsize(SCALARS[t]), 1)
    out, n = b"", 0
    with open(path, "rb") as f:
        f.seek(16)
        for _ in range(read(f, "<Q")):
            a, key = f.tell(), string(f)
            skip(f, read(f, "<I"))
            if key.startswith("tokenizer."):
                b = f.tell()
                f.seek(a)
                out, n = out + f.read(b - a), n + 1
    return out, n


def like(model_path, out_path):
    """A small made-up model in 32-bit floats with a real one's tokens, which llama.cpp computes without rounding any input."""
    vocab = header(model_path)[1]["token_embd.weight"][0][1]
    print(tiny(out_path, 7, types=(F32,), window=16, vocab=vocab, edge=F32, more=tokenizer_of(model_path)))


def tokens_of(results, out_path):
    """The tokens that llama-results made of its text, as the engine reads a prompt."""
    dims, _, offset, _ = header(results)[1]["tokens"]
    with open(results, "rb") as f:
        f.seek(offset)
        t = np.fromfile(f, "<i4", math.prod(dims))
    t.astype("<u4").tofile(out_path)
    print(f"{out_path}: {len(t)} tokens")


def passes(m, tokens, cuts):
    """The tokens in batches of the given sizes: (logits at every position, the blocks' keys and values)."""
    states, at, out = [None] * m.blocks, 0, []
    for n in cuts:
        x = rms(m.embed(tokens[at:at + n]), m.eps)
        for b in range(m.blocks):
            states[b] = m.block(b, x, states[b])
        out.append(m.ends(m.product(m.final(x), "output.weight")))
        at += n
    return np.concatenate(out), states


def selfcheck():
    """What can be checked without the model file: small models in every packing of the real files, in batches and token by token."""
    import kquants
    packings = [t for t in kquants.BLOCK if t not in (13, 14)] + [13, 14, Q8_0, BF16]
    tokens = np.random.default_rng(2).integers(0, 64, 50).tolist()
    with tempfile.TemporaryDirectory() as folder:
        path = tiny(os.path.join(folder, "tiny.gguf"), 3, types=packings)
        for f64, limit in ((True, 1e-12), (False, 2e-4)):
            with Model(path, threads=2, f64=f64) as m:
                whole, states = passes(m, tokens, [50])
                far = []
                for cuts in ([1] * 50, [1, 5, 2, 42], [30, 20]):
                    y, st = passes(m, tokens, cuts)
                    far.append(max(np.abs(y - whole).max() / np.abs(whole).max(), *(np.abs(a - b).max() / np.abs(a).max() for one, two in zip(states, st) for a, b in zip(one, two))))
                    assert far[-1] < limit, (f64, cuts, far)
                # What a token 16 or more positions back says reaches a position by the global blocks alone: with none of them it does not.
                assert np.abs(whole).max() <= 20 and np.abs(whole).max() > 1, "the soft cap"
                print(f"small model, packings {sorted({t[1] for t in m.at.values()})}, {64 if f64 else 32} bits, 50 tokens: one at a time, in batches of 1, 5, 2, 42 "
                      f"and of 30, 20 against one batch: the largest difference of logits, keys and values, as a share of the largest number, {', '.join(f'{v:.1e}' for v in far)}")
        store_json(os.path.join(folder, "all.json"), tokens)
        out = os.path.join(folder, "a")
        while not os.path.exists(os.path.join(out, "run.json")) or not base.load_json(os.path.join(out, "run.json"))["done"]:
            run(path, os.path.join(folder, "all.json"), out, 0, "--logits", "all", "--tensors", "all", "--threads", "2")
        with Model(path, threads=2) as m:
            y = passes(m, tokens, [50])[0].astype(np.float64)
        assert np.array_equal(y.astype(np.float32), np.load(os.path.join(out, "logits.npy")))
        p = y - np.log(np.exp(y).sum(1, keepdims=True))
        assert np.allclose(np.load(os.path.join(out, "head.npz"))["nll"][1:], -p[np.arange(49), tokens[1:]], atol=1e-5)
        check(out, os.path.join(folder, "check.bin"))
        assert os.path.getsize(os.path.join(folder, "check.bin")) == 4 * (8 + 50 + 50 * 8 * 256 + 50 * 64)
    print("selfcheck: small models in batches and token by token, a pass in jobs, its check file: all right")


if __name__ == "__main__":
    commands = {"selfcheck": selfcheck, "run": run, "compare": base.compare, "check": check, "like": like, "tokens": tokens_of, "guess": guess}
    commands["text"] = lambda model, tokens: print(base.spell(model, read_tokens(tokens)))
    if sys.argv[1:2] and sys.argv[1] in commands:
        commands[sys.argv[1]](*sys.argv[2:])
    else:
        sys.exit(__doc__)
