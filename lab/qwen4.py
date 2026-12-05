"""Qwen3.8-Flash-Next (qwen4exp) read straight from its GGUF file: exact inference on the CPU. Qwen4-35B-A3B,
the same architecture smaller (docs/qwen4-35b.md), reads the same way: every size is its file's.

docs/qwen4exp.md is the model; the sections named below are that document's. Weights stay
packed as stored (IQ4_NL experts, Q8_0, Q4_0, BF16, F16, F32; in unsloth's files of Qwen4-35B-A3B
also Q4_K, Q5_K, Q6_K and IQ4_XS, which lab/kquants.py decodes, docs/quants.md) and are decoded to
fp32 where they are used; all math is fp32. A layer's fixed weights are decoded once per layer; routed
experts are read from the file as the tokens pick them, three matrices of 921,600 bytes each.

Positions are processed layer by layer, all tokens of a segment at once, with every state
of docs/qwen4exp.md section 11 carried from one segment to the next: `--split S` runs the
first S tokens and then the rest, which must give what one segment gives (the lab against
itself), and is how the engine will run a prompt and then a reply.

A pass reads tens of GB, so it runs in rig jobs and resumes: STATE_DIR keeps one file per
finished layer and the logits at the end. Run the same command again until it says done.

`--top-k N` sets the indexer's budget in positions (2048 in the file), so that a short prompt
exercises the sparse attention; llama.cpp takes the same as
`--override-kv qwen4exp.attention.indexer.top_k=int:N`. `--like-llama-cpu` rounds the input of
every product with quantized weights as llama.cpp's CPU code does (8-bit blocks; bf16 for BF16
weights). That is not the model: it shows whether what separates us from llama.cpp is that
rounding and nothing else. `--fixed8 FILE` reads the tensors that FILE holds (lab/qfixed8.py: the
always-used tensors of the model's 8-bit file) from it, each by its own type: the reference of the
engine's KEYHOLE_FIXED8.

    python -I lab/qwen4.py selfcheck                                   # no model: decoders, hash, small cases
    python -I lab/qwen4.py tokens RESULTS.gguf OUT.json                # the tokens of a llama-results file
    python -I lab/qwen4.py run MODEL TOKENS.json STATE_DIR SECONDS [--split S] [--top-k N] [--like-llama-cpu] [--fixed8 FILE]
    python -I lab/qwen4.py compare STATE_DIR RESULTS.gguf [RESULTS2.gguf ...]
    python -I lab/qwen4.py same STATE_A STATE_B                        # two passes against each other
    python -I lab/qwen4.py expert-check MODEL OUT.bin [LAYER EXPERT]   # one expert's input and output
    python -I lab/qwen4.py model-check STATE_DIR OUT.bin               # a finished pass, for the engine
    python -I lab/qwen4.py warm STATE_DIR OUT.bin [COUNT]              # its routing, as the engine's warm-up file

MODEL is the first shard (`...-00001-of-00002.gguf`); each tensor is read from the shard that holds it
(Flash-Next's are all in the second; Qwen4-35B-A3B's in the first, but its n-gram table, which is the second).
RESULTS.gguf is what `llama-results -p PROMPT -o RESULTS.gguf` writes: the prompt's tokens
and llama.cpp's f32 logits at every position.
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I leaves the script's own directory out
from gguf_bytes import header
import kquants

F32, F16, Q4_0, Q5_1, Q8_0, IQ4_NL, BF16 = 0, 1, 2, 7, 8, 20, 30  # ggml tensor types
BYTES32 = {F32: 128, F16: 64, BF16: 64, Q4_0: 18, Q5_1: 24, Q8_0: 34, IQ4_NL: 18}  # bytes per 32 weights
# ggml's packings of 256 weights (unsloth's files of Qwen4-35B-A3B, docs/quants.md): Q4_K, Q5_K, Q6_K, IQ4_XS,
# decoded by lab/kquants.py as ggml-quants.c decodes them.
BYTES256 = kquants.BLOCK
IQ4 = torch.tensor([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=torch.float32)
EPS = 1e-6
PREFIX = "qwen4exp."
torch.set_grad_enabled(False)


def row_bytes(typ, n):
    """Bytes of a row of n weights of ggml type typ as the file stores it."""
    return n // 256 * BYTES256[typ] if typ in BYTES256 else n * BYTES32[typ] // 32


def decode(raw, typ):
    """Packed bytes (flat uint8 tensor) -> the fp32 weights they hold, flat (section 2)."""
    if typ in BYTES256:
        return torch.from_numpy(kquants.dequantize(typ, raw.numpy()).copy())
    if typ == F32:
        return raw.view(torch.float32)
    if typ == F16:
        return raw.view(torch.float16).float()
    if typ == BF16:
        return raw.view(torch.bfloat16).float()
    if typ == Q8_0:  # f16 scale, 32 int8
        b = raw.view(-1, 34)
        return (b[:, 2:].contiguous().view(torch.int8).float() * b[:, :2].contiguous().view(torch.float16).float()).flatten()
    if typ == Q5_1:  # dequantize_row_q5_1: f16 d and m, 32 fifth bits, 16 bytes of nibbles; weight j's code * d + m
        b = raw.view(-1, 24)
        d, m = b[:, 0:2].contiguous().view(torch.float16).float(), b[:, 2:4].contiguous().view(torch.float16).float()
        qh, qs, j = b[:, 4:8].contiguous().view(torch.int32), b[:, 8:24].int(), torch.arange(16)
        codes = torch.cat([(qs & 15) | (((qh >> j) & 1) << 4), (qs >> 4) | (((qh >> (j + 16)) & 1) << 4)], dim=1)
        return (codes.float() * d + m).flatten()
    # Q4_0 and IQ4_NL: f16 scale, 16 bytes; low nibbles are weights 0..15, high nibbles 16..31
    b = raw.view(-1, 18)
    d = b[:, :2].contiguous().view(torch.float16).float()
    codes = torch.cat([b[:, 2:] & 15, b[:, 2:] >> 4], dim=1)
    if typ == Q4_0:
        return ((codes.float() - 8) * d).flatten()
    assert typ == IQ4_NL, f"ggml type {typ} is not used by this model"
    return (IQ4[codes.long()] * d).flatten()


def rms(v):
    return v * torch.rsqrt(v.square().mean(-1, keepdim=True) + EPS)


def q8(x):
    """x rounded as llama.cpp's CPU code rounds the input of a product with Q8_0, Q4_0 or IQ4_NL
    weights (ggml-cpu/arch/x86/quants.c quantize_row_q8_0): blocks of 32, codes round(x * 127 / amax)
    to nearest even, times the scale amax / 127 stored in f16."""
    b = x.reshape(*x.shape[:-1], -1, 32)
    amax = b.abs().amax(-1, keepdim=True)
    codes = torch.round(b * torch.where(amax > 0, 127 / amax, torch.zeros_like(amax)))
    return (codes * (amax / 127).half().float()).reshape(x.shape)


def rope(v, pos, base):
    """NeoX-style RoPE on dims 0..63 of each head: v [T, heads, dim], pos [T] (section 7), or [T, 3]: the
    M-RoPE positions (t, h, w) of docs/qwen4-vision.md section 6, where frequency i turns by axis i mod 3.
    The angles as transformers computes them, frequencies and position x frequency in f32: in f64 they are
    4e-5 rad off these at position 1,845 and 6e-4 at 32,767, and the indexer makes block choices of them."""
    inv = 1.0 / (base ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64))
    ang = (pos.float()[:, None] if pos.dim() == 1 else pos.float()[:, torch.arange(32) % 3]) * inv  # [T, 32]
    cos, sin = ang.cos()[:, None, :], ang.sin()[:, None, :]
    a, b = v[..., :32], v[..., 32:64]
    return torch.cat([a * cos - b * sin, a * sin + b * cos, v[..., 64:]], dim=-1)


class Qwen4:
    def __init__(self, path, tensors_path=None):
        arrays = ("ple.layer_multipliers", "ple.head_offsets", "ple.head_vocab_sizes", "attention.recurrent_layers")
        meta = header(path, keep=tuple(PREFIX + k for k in arrays))[0]
        m = lambda key: meta[PREFIX + key]
        # A file that holds its drafting head as a last block (Qwen4-35B-A3B's) counts it among its blocks.
        self.layers = m("block_count") - meta.get(PREFIX + "nextn_predict_layers", 0)
        self.d, self.streams, self.low = m("embedding_length"), m("hyper_connection.count"), m("hyper_connection.low_rank")
        self.recurrent = m("attention.recurrent_layers")
        self.ple_layers = m("ple.layers")
        self.top_k, self.n_exp = m("expert_used_count"), m("expert_count")
        self.base = m("rope.freq_base")
        self.idx_budget, self.block = m("attention.indexer.top_k"), 4
        self.n_k, self.n_v, self.d_head = m("ssm.group_count"), m("ssm.time_step_rank"), m("ssm.state_size")
        self.mult = [int(v) for v in m("ple.layer_multipliers")]
        self.offsets = [int(v) for v in m("ple.head_offsets")]
        self.sizes = [int(v) for v in m("ple.head_vocab_sizes")]
        self.reset = m("ple.eos_token_id")
        self.image_token = m("ple.image_token_id")  # the placeholder an image's rows replace (docs/qwen4-vision.md)
        self.heads, self.kv, self.dim = m("attention.head_count"), m("attention.head_count_kv"), m("attention.key_length")
        assert self.dim == 256 and self.heads % self.kv == 0
        assert (m("rope.dimension_count"), m("ple.ngram_size"), m("ple.heads_per_ngram"), m("ple.conv_kernel")) == (64, 3, 8, 4)
        assert m("attention.layer_norm_rms_epsilon") == np.float32(EPS)
        # The shards: `file` is the one that holds the experts (or the one file given, a head's); a tensor of another
        # shard is read from that one.
        if tensors_path:
            shards = [tensors_path]
        elif "-00001-of-" in path:
            shards = [path.replace("-00001-of-", f"-{i:05d}-of-") for i in range(1, int(path.split("-of-")[1][:5]) + 1)]
        else:
            shards = [path]
        held = {s: header(s)[1] for s in shards}
        self.tensors_path = next((s for s in shards if "blk.0.ffn_gate_exps.weight" in held[s]), shards[0])
        self.tensors = dict(held[self.tensors_path])
        self.file = open(self.tensors_path, "rb")
        self.elsewhere = {}  # tensors of another shard, or that `take` gave another file: name -> that file
        for s in shards:
            if s != self.tensors_path and held[s]:
                f = open(s, "rb")
                for name, t in held[s].items():
                    self.tensors[name], self.elsewhere[name] = t, f
        self.ff = next(t[0][1] for name, t in self.tensors.items() if name.endswith(".ffn_gate_exps.weight"))  # an expert's width
        self.cache = {}  # the current layer's decoded fixed weights
        self.bytes_read = 0
        self.like_llama_cpu = False  # True: round activations as llama.cpp's CPU code does (`mm`); not the model

    def take(self, path):
        """The tensors a file of some of this model's tensors holds (lab/qfixed8.py: the 8-bit file's always-used
        ones, `--fixed8`), each in its own packing, in place of this file's. Returns how many."""
        f, tensors = open(path, "rb"), header(path)[1]
        for name, t in tensors.items():
            assert name in self.tensors and self.tensors[name][0] == t[0], f"{path}: {name} is not one of this model's tensors"
            self.tensors[name], self.elsewhere[name] = t, f
        return len(tensors)

    def rows(self, name, start, count):
        """Rows start..start+count-1 of a tensor as fp32 [count, row length], read from the file."""
        dims, typ = self.tensors[name][:2]
        row = row_bytes(typ, dims[0])
        f = self.elsewhere.get(name, self.file)
        f.seek(self.tensors[name][2] + start * row)
        raw = np.fromfile(f, np.uint8, count * row)
        assert raw.size == count * row, f"{name}: the file ends early"
        self.bytes_read += raw.size
        return decode(torch.from_numpy(raw), typ).view(count, dims[0])

    def W(self, name):
        """A whole fixed tensor as [rows, row length] (a 1-D tensor is one row), kept for the layer."""
        if name not in self.cache:
            self.cache[name] = self.rows(name, 0, math.prod(self.tensors[name][0][1:]))
        return self.cache[name]

    def vec(self, name):
        return self.W(name).flatten()

    def mm(self, x, name, start=None, count=None):
        """x [n, in] times a tensor's matrix (or rows start..start+count-1 of it), transposed: [n, rows]."""
        w = self.W(name) if start is None else self.rows(name, start, count)
        typ = self.tensors[name][1]
        if self.like_llama_cpu and typ in (Q8_0, Q4_0, IQ4_NL):
            x = q8(x)
        elif self.like_llama_cpu and typ == BF16:
            x = x.bfloat16().float()
        return x @ w.T

    # ---- section 5: the mixer of the four residual streams
    def mix(self, x, norm, down, up):
        """x [T, 4, d] -> block input h [T, d] and the streams' write-back weights [T, 4] (None at the output)."""
        n = rms(x) * self.vec(norm).view(self.streams, self.d)
        c = self.mm(n.flatten(1), down) / self.streams
        g = self.mm(F.silu(c[:, : self.low]), up)
        h = (n * torch.sigmoid(g.view_as(n))).mean(1)
        return h, (2 * torch.sigmoid(c[:, self.low :]) if c.shape[1] > self.low else None)

    # ---- section 6: the linear-attention layer
    def linear_attention(self, l, h, st):
        p, T, nk, nv, dh = f"blk.{l}.", h.shape[0], self.n_k, self.n_v, self.d_head
        P = self.mm(h, p + "attn_qkv_gate.weight")
        B = self.mm(h, p + "ssm_beta_alpha.weight")
        w = self.W(p + "ssm_conv1d.weight")  # [10240, 4]: tap 3 is the token itself
        ch = 2 * nk * dh + nv * dh
        c = torch.cat([st.get("conv", torch.zeros(3, ch)), P[:, :ch]])
        st["conv"] = c[-3:]
        u = F.silu(sum(w[:, j] * c[j : j + T] for j in range(4)))
        q = u[:, : nk * dh].view(T, nk, dh)
        k = u[:, nk * dh : 2 * nk * dh].view(T, nk, dh)
        v = u[:, 2 * nk * dh :].view(T, nv, dh)
        q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + EPS)
        k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + EPS)
        beta = torch.sigmoid(B[:, :nv])
        g = self.vec(p + "ssm_a") * F.softplus(B[:, nv:] + self.vec(p + "ssm_dt.bias"))
        head = torch.arange(nv) % nk  # value head j reads key head j mod 16 (the file's tiled order)
        S = st.get("S", torch.zeros(nv, dh, dh))  # S[j][a][b]: a over key dims, b over value dims
        out = torch.empty(T, nv, dh)
        for t in range(T):
            qt, kt = q[t, head], k[t, head]
            S = S * torch.exp(g[t])[:, None, None]
            delta = beta[t][:, None] * (v[t] - torch.einsum("jab,ja->jb", S, kt))
            S = S + kt[:, :, None] * delta[:, None, :]
            out[t] = torch.einsum("jab,ja->jb", S, qt) / math.sqrt(dh)
        st["S"] = S
        z = P[:, ch:].view(T, nv, dh)
        o = rms(out) * self.vec(p + "ssm_norm.weight") * torch.sigmoid(z)
        return self.mm(o.flatten(1), p + "ssm_out.weight")

    # ---- section 7: the sparse attention and its indexer
    def attention(self, l, h, st, pos, rpos=None):
        """pos: the tokens' places in the sequence; rpos: their rotary positions, pos unless an image gave M-RoPE ones."""
        p, T, rpos = f"blk.{l}.", h.shape[0], pos if rpos is None else rpos
        H, KV, D, G = self.heads, self.kv, self.dim, self.heads // self.kv
        Q = self.mm(h, p + "attn_q.weight").view(T, H, 2 * D)
        q = rope(rms(Q[..., :D]) * self.vec(p + "attn_q_norm.weight"), rpos, self.base)
        k = rope(rms(self.mm(h, p + "attn_k.weight").view(T, KV, D)) * self.vec(p + "attn_k_norm.weight"), rpos, self.base)
        v = self.mm(h, p + "attn_v.weight").view(T, KV, D)
        st["k"] = k = torch.cat([st.get("k", torch.zeros(0, KV, D)), k])
        st["v"] = v = torch.cat([st.get("v", torch.zeros(0, KV, D)), v])
        sel = self.select(l, h, st, pos, rpos)  # [T, all positions so far]
        score = torch.einsum("thd,shd->hts", q, k.repeat_interleave(G, dim=1)) / 16
        a = score.masked_fill(~sel, float("-inf")).softmax(-1)
        o = torch.einsum("hts,shd->thd", a, v.repeat_interleave(G, dim=1)) * torch.sigmoid(Q[..., D:])
        return self.mm(o.flatten(1), p + "attn_output.weight")

    def select(self, l, h, st, pos, rpos=None):
        """Which positions each query may read: the best blocks of 4 by the indexer, and the tail."""
        p, T, B, rpos = f"blk.{l}.", h.shape[0], self.block, pos if rpos is None else rpos
        iq = rope(rms(self.mm(h, p + "indexer.q_proj.weight").view(T, 4, 128)) * self.vec(p + "indexer.q_norm.weight"), rpos, self.base)
        st["kr"] = kr = torch.cat([st.get("kr", torch.zeros(0, 128)), self.mm(h, p + "indexer.k_proj.weight")])  # raw keys
        st["rpos"] = all_rpos = torch.cat([st.get("rpos", rpos[:0]), rpos])
        n_all = kr.shape[0]
        nb = n_all // B
        K = rms(kr[: nb * B].view(nb, B, 128).mean(1)) * self.vec(p + "indexer.k_norm.weight")
        K = rope(K[:, None, :], all_rpos[: nb * B : B], self.base)[:, 0]  # each pooled key turned to its block's first position
        sel = torch.zeros(T, n_all, dtype=torch.bool)
        for t in range(T):
            n = (int(pos[t]) + 1) // B  # complete blocks the token sees
            if n:
                s = torch.relu(iq[t] @ K[:n].T).sum(0) / math.sqrt(128)
                for b in s.topk(min(self.idx_budget // B, n)).indices.tolist():
                    sel[t, b * B : b * B + B] = True
            sel[t, n * B : int(pos[t]) + 1] = True
        return sel

    # ---- section 9: the MoE
    def expert(self, l, e, x):
        """Routed expert e of layer l on rows x [n, d]."""
        p, f = f"blk.{l}.", self.ff
        gate = self.mm(x, p + "ffn_gate_exps.weight", e * f, f)
        up = self.mm(x, p + "ffn_up_exps.weight", e * f, f)
        return self.mm(F.silu(gate) * up, p + "ffn_down_exps.weight", e * self.d, self.d)

    def moe(self, l, h):
        p = f"blk.{l}."
        top, idx = self.mm(h, p + "ffn_gate_inp.weight").softmax(-1).topk(self.top_k, dim=-1)
        w = top / top.sum(-1, keepdim=True)
        out = torch.zeros_like(h)
        for e in idx.unique().tolist():
            rows, rank = torch.where(idx == e)
            out.index_add_(0, rows, self.expert(l, e, h[rows]) * w[rows, rank, None])
        shared = self.mm(F.silu(self.mm(h, p + "ffn_gate_shexp.weight")) * self.mm(h, p + "ffn_up_shexp.weight"), p + "ffn_down_shexp.weight")
        return out + torch.sigmoid(self.mm(h, p + "ffn_gate_inp_shexp.weight")) * shared, idx, w

    # ---- section 8: the n-gram lookup
    def ngram_rows(self, tokens, before):
        """Table rows [T, 16] for the tokens of a segment; `before` holds the two tokens before it."""
        ctx, out = list(before), []
        for t in tokens:
            c1 = ctx[-1]
            c2 = ctx[-2] if c1 != self.reset else self.reset
            h2 = (t * self.mult[0]) ^ (c1 * self.mult[1])
            h3 = h2 ^ (c2 * self.mult[2])
            out.append([(h2 if i < 8 else h3) % self.sizes[i] + self.offsets[i] for i in range(16)])
            ctx.append(t)
        return out

    def ple(self, l, x, st, tokens):
        p, T, D = f"blk.{l}.", x.shape[0], self.streams * self.d
        rows = self.ngram_rows(tokens, st.get("tokens", [self.reset, self.reset]))
        st["tokens"] = ([self.reset, self.reset] + st.get("tokens", []) + list(tokens))[-2:]
        E = torch.stack([torch.cat([self.rows("per_layer_token_embd.weight", r, 1)[0] for r in rt]) for rt in rows])
        key = rms(self.mm(E, p + "ple_key.weight").view(T, self.streams, self.d)) * self.vec(p + "ple_norm_key.weight").view(self.streams, self.d)
        query = rms(x) * self.vec(p + "ple_norm_query.weight").view(self.streams, self.d)
        z = (key * query).sum(-1) / math.sqrt(self.d)
        gv = torch.sigmoid(z.sign() * z.abs().clamp_min(1e-6).sqrt())[..., None] * self.mm(E, p + "ple_value.weight")[:, None, :]
        c = torch.cat([st.get("c", torch.zeros(9, D)), (rms(gv) * self.vec(p + "ple_norm_conv.weight").view(self.streams, self.d)).flatten(1)])
        st["c"] = c[-9:]
        w = self.W(p + "ple_conv1d.weight")  # [10240, 4], dilation 3: tap j reads 3 (3 - j) positions back
        u = sum(w[:, j] * c[3 * j : 3 * j + T] for j in range(4))
        return x + gv + F.silu(u).view_as(x)

    # ---- section 4: a layer, the embedding and the output
    def embed(self, tokens):
        e = torch.stack([self.rows("token_embd.weight", t, 1)[0] for t in tokens])
        return e[:, None, :].repeat(1, self.streams, 1)

    def layer(self, l, x, st, tokens, pos, rpos=None):
        """Layer l on the residual x [T, 4, d] of a segment: (new x, the MoE's input, picks, weights,
        the token mixer's input)."""
        p = f"blk.{l}."
        if l in self.ple_layers:
            x = self.ple(l, x, st, tokens)
        h1, w = self.mix(x, p + "hc_attn_norm.weight", p + "hc_attn_down_inject.weight", p + "hc_attn_up.weight")
        y = self.linear_attention(l, h1, st) if self.recurrent[l] else self.attention(l, h1, st, pos, rpos)
        x = x + w[..., None] * y[:, None, :]
        h, w = self.mix(x, p + "hc_ffn_norm.weight", p + "hc_ffn_down_inject.weight", p + "hc_ffn_up.weight")
        y, idx, rw = self.moe(l, h)
        return x + w[..., None] * y[:, None, :], h, idx, rw, h1

    def logits(self, x):
        h = self.mix(x, "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight")[0]
        n = self.tensors["output.weight"][0][1]
        return torch.cat([self.mm(h, "output.weight", i, min(16384, n - i)) for i in range(0, n, 16384)], dim=-1)


def run(model_path, tokens_path, state_dir, seconds=100, *opts):
    """One resumable pass over a JSON list of token ids, or an image prompt's {"tokens", "positions" [T][3],
    "image": embeddings.npy} (lab/qwen4_vision_llama.py); writes STATE_DIR/L{l}.pt per layer and logits.npy."""
    t0 = time.time()
    split = int(opts[opts.index("--split") + 1]) if "--split" in opts else None
    os.makedirs(state_dir, exist_ok=True)
    spec = json.load(open(tokens_path))
    image = isinstance(spec, dict)  # an image prompt (docs/qwen4-vision.md): tokens, M-RoPE positions, the image's embeddings
    tokens = spec["tokens"] if image else spec
    rpos = torch.tensor(spec["positions"]) if image else None
    model = Qwen4(model_path)
    if "--top-k" in opts:  # the indexer's budget in positions, to make the attention sparse on a short prompt
        model.idx_budget = int(opts[opts.index("--top-k") + 1])
    model.like_llama_cpu = "--like-llama-cpu" in opts
    fixed8 = opts[opts.index("--fixed8") + 1] if "--fixed8" in opts else None  # the 8-bit file's always-used tensors (KEYHOLE_FIXED8)
    if fixed8:
        print(f"--fixed8: {model.take(fixed8)} tensors from {fixed8}", flush=True)
    segments = [(0, split), (split, len(tokens))] if split else [(0, len(tokens))]
    setting = {"tokens": tokens, "segments": segments, "budget": model.idx_budget, "like_llama_cpu": model.like_llama_cpu}
    if fixed8:
        setting["fixed8"] = os.path.basename(fixed8)
    if image:
        setting.update(positions=spec["positions"], image=spec["image"])
    done = sorted(int(f[1:3]) for f in os.listdir(state_dir) if f.startswith("L") and f.endswith(".pt"))
    if done:
        saved = torch.load(os.path.join(state_dir, f"L{done[-1]:02d}.pt"))
        assert all(saved.get(k) == v for k, v in setting.items()), "STATE_DIR holds another run"
        x = saved["x"]
    else:
        x = model.embed(tokens)
        if image:  # the image's rows replace the embedding of its placeholder token, in all four streams
            at, rows = torch.tensor(tokens) == model.image_token, torch.from_numpy(np.load(spec["image"])).float()
            assert int(at.sum()) == rows.shape[0], f"{int(at.sum())} image tokens for {rows.shape[0]} rows"
            x[at] = rows[:, None, :]
    took = 0.0
    for l in range(done[-1] + 1 if done else 0, model.layers):
        if time.time() - t0 + 1.5 * took > float(seconds):
            print(f"stopped before layer {l} after {time.time() - t0:.0f} s: run again to go on", flush=True)
            return
        t1, model.cache, model.bytes_read = time.time(), {}, 0
        # Layer by layer, so a layer's state (section 11) lives only while its segments run through it.
        st, outs = {}, []
        for a, b in segments:
            outs.append(model.layer(l, x[a:b], st, tokens[a:b], torch.arange(a, b), None if rpos is None else rpos[a:b]))
        x = torch.cat([o[0] for o in outs])
        torch.save({**setting, "x": x, "moe_input": torch.cat([o[1] for o in outs]), "picks": torch.cat([o[2] for o in outs]), "experts": model.n_exp,
                    "weights": torch.cat([o[3] for o in outs]), "mixer_input": torch.cat([o[4] for o in outs])},
                   os.path.join(state_dir, f"L{l:02d}.pt"))
        took = time.time() - t1
        print(f"layer {l:2d} ({'linear' if model.recurrent[l] else 'attention'}) {took:5.1f} s, {model.bytes_read / 1e9:.2f} GB read", flush=True)
    if not os.path.exists(os.path.join(state_dir, "logits.npy")):
        if time.time() - t0 + 10 > float(seconds):
            print("stopped before the logits: run again to go on", flush=True)
            return
        model.cache = {}
        np.save(os.path.join(state_dir, "logits.npy"), model.logits(x).numpy())
    print(f"done: {state_dir}/logits.npy, {len(tokens)} positions, {time.time() - t0:.0f} s", flush=True)


def load_pass(state_dir):
    """A finished pass: (tokens, logits [T, vocab], per layer: residual after it, MoE input, picks, weights)."""
    count = len([f for f in os.listdir(state_dir) if f.startswith("L") and f.endswith(".pt")])
    layers = [torch.load(os.path.join(state_dir, f"L{l:02d}.pt")) for l in range(count)]
    return layers[0]["tokens"], np.load(os.path.join(state_dir, "logits.npy")), layers


def llama_results(path):
    """A file from llama-results: (tokens, f32 logits [T, vocab])."""
    t = header(path)[1]
    with open(path, "rb") as f:
        f.seek(t["tokens"][2])
        tokens = np.fromfile(f, np.int32, t["tokens"][0][0])
        f.seek(t["logits"][2])
        logits = np.fromfile(f, np.float32, math.prod(t["logits"][0])).reshape(len(tokens), -1)  # token-major, whatever the dims say
    return tokens.tolist(), logits


def tokens(results_path, out_path):
    """The tokens of a llama-results file as a JSON list, and beside it as u32 (OUT.bin) for the engine."""
    toks = llama_results(results_path)[0]
    json.dump(toks, open(out_path, "w"))
    np.array(toks, dtype="<u4").tofile(os.path.splitext(out_path)[0] + ".bin")


def distance(ref, other):
    """Per position: KL(ref || other) in nats, top-1 agreement, largest logit difference after centring."""
    ref, other = torch.from_numpy(ref).double(), torch.from_numpy(other).double()
    lp, lq = ref.log_softmax(-1), other.log_softmax(-1)
    kl = (lp.exp() * (lp - lq)).sum(-1)
    centre = lambda z: z - z.mean(-1, keepdim=True)
    return kl.numpy(), (ref.argmax(-1) == other.argmax(-1)).numpy(), (centre(ref) - centre(other)).abs().max(-1).values.numpy()


def compare(state_dir, *results):
    """Our logits against llama.cpp's at every position; with two llama.cpp files, also theirs against each other."""
    ours_tokens, ours = load_pass(state_dir)[:2]
    runs = {}
    for path in results:
        toks, lg = llama_results(path)
        assert toks == ours_tokens, f"{path} holds other tokens"
        runs[os.path.basename(path)] = lg
    names = list(runs)
    pairs = [(n, "ours", runs[n], ours) for n in names] + [(names[i], names[j], runs[names[i]], runs[names[j]]) for i in range(len(names)) for j in range(i + 1, len(names))]
    print(f"{len(ours_tokens)} positions")
    for a, b, x, y in pairs:
        kl, agree, dmax = distance(x, y)
        print(f"{a} vs {b}: same top token at {agree.sum()}/{len(agree)} positions; KL mean {kl.mean():.2e} max {kl.max():.2e}; largest logit difference {dmax.max():.3f}")
        print("    KL by position: " + " ".join(f"{v:.0e}" for v in kl))
        for t in np.nonzero(~agree)[0]:  # where the top token differs: how close the first two were
            gap = lambda z: np.diff(np.sort(z[t])[-2:])[0]
            print(f"    position {t}: {a} picks {x[t].argmax()} (lead {gap(x):.3f} over its second), {b} picks {y[t].argmax()} (lead {gap(y):.3f})")
    top = ours.argmax(-1)
    print("our top tokens: " + " ".join(str(t) for t in top))
    print("our lead of the top token over the second, smallest: " + f"{min(np.diff(np.sort(ours, -1)[:, -2:], axis=-1)[:, 0]):.3f}")


def same(a, b):
    """Two passes over the same tokens (one segment against two, say): how far apart, layer by layer."""
    ta, la, pa = load_pass(a)
    tb, lb, pb = load_pass(b)
    assert ta == tb
    for l in range(len(pa)):
        x, y = pa[l]["x"], pb[l]["x"]
        a, b = pa[l]["picks"], pb[l]["picks"]
        shared = (a[:, :, None] == b[:, None, :]).any(-1).float().mean().item()  # as sets: a swap of two ranks is the same experts
        print(f"layer {l:2d}: residual relative difference {((x - y).norm() / x.norm()).item():.2e}, picks shared {shared:.4f}")
    kl, agree, dmax = distance(la, lb)
    print(f"logits: same top token at {agree.sum()}/{len(agree)}; KL max {kl.max():.2e}; largest logit difference {dmax.max():.2e}")


def expert_check(model_path, out_path, layer=5, expert=7):
    """One routed expert on one input, for the engine to reproduce: u32 layer, u32 expert, then the
    input [d] and the output [d] as little-endian f32 (the format of gpt-oss's expert-check)."""
    model = Qwen4(model_path)
    x = torch.sin(torch.arange(model.d) * 0.1)
    y = model.expert(int(layer), int(expert), x[None])[0]
    with open(out_path, "wb") as f:
        f.write(np.array([layer, expert], dtype="<u4").tobytes() + x.numpy().astype("<f4").tobytes() + y.numpy().astype("<f4").tobytes())


def model_check(state_dir, out_path):
    """A finished pass for the engine to reproduce (`engine verify`), in the layout the engine's
    author asked for. Little-endian, blocks in this order:
      6 u32   layers L, tokens T, width d, vocabulary V, experts used K, experts E (Flash-Next: 48, T, 2560, 248320,
              10, 512; Qwen4-35B-A3B: 40, T, 2048, 248320, 8, 256)
      u32     [T]               the tokens
      f32     [T][L][d]         the MoE's input h' of every layer (section 5's second mixer)
      u16     [T][L][K]         the experts picked, best first
      f32     [T][L][d]         the token mixer's input h of every layer (the first mixer)
      f32     [T][V]            the natural log-softmax of the logits at every position
    E is what the pass recorded (`run`), 512 for a pass that recorded none (Flash-Next's before Qwen4-35B-A3B)."""
    toks, logits, layers = load_pass(state_dir)
    stack = lambda key: torch.stack([p[key] for p in layers], 1).numpy()  # [tokens, layers, ...]
    picks = stack("picks")
    logp = torch.from_numpy(logits).double().log_softmax(-1).float().numpy()
    with open(out_path, "wb") as f:
        experts = layers[0].get("experts", 512)
        f.write(np.array([len(layers), len(toks), layers[0]["moe_input"].shape[-1], logp.shape[-1], picks.shape[-1], experts], dtype="<u4").tobytes())
        f.write(np.array(toks, dtype="<u4").tobytes())
        f.write(stack("moe_input").astype("<f4").tobytes())
        f.write(picks.astype("<u2").tobytes())
        f.write(stack("mixer_input").astype("<f4").tobytes())
        f.write(logp.astype("<f4").tobytes())


def warm(state_dir, out_path, count=None):
    """The routing of a pass's first `count` tokens (all by default) as the engine's warm-up file (tiers.rs
    Trace::write_wide): u32 layers, tokens, experts used, experts; then the picks
    [token][layer][used], best first, one byte each where a layer has 256 experts or fewer (u16 above that)."""
    toks, _, layers = load_pass(state_dir)
    experts = layers[0].get("experts", 512)
    picks = torch.stack([p["picks"] for p in layers], 1).numpy()[: int(count) if count else None]
    with open(out_path, "wb") as f:
        f.write(np.array([picks.shape[1], picks.shape[0], picks.shape[2], experts], dtype="<u4").tobytes())
        f.write(picks.astype(np.uint8 if experts <= 256 else "<u2").tobytes())
    print(f"{out_path}: {picks.shape[0]} tokens, {picks.shape[1]} layers, {experts} experts, {os.path.getsize(out_path):,} bytes")


def selfcheck():
    """What can be checked without the model file."""
    # decoders, on hand-built blocks
    d = np.float16(0.5).tobytes()
    blk = lambda b: torch.frombuffer(bytearray(b), dtype=torch.uint8)
    assert decode(blk(d + np.arange(-16, 16, dtype=np.int8).tobytes()), Q8_0).tolist() == [v / 2 for v in range(-16, 16)]
    nib = bytes(j | (15 - j) << 4 for j in range(16))
    assert decode(blk(d + nib), Q4_0).tolist() == [(j - 8) / 2 for j in range(16)] + [(7 - j) / 2 for j in range(16)]
    assert decode(blk(d + nib), IQ4_NL).tolist() == [IQ4[j].item() / 2 for j in range(16)] + [IQ4[15 - j].item() / 2 for j in range(16)]
    qh = 0xA5C3_0F96  # weight j's fifth bit is bit j
    bit = lambda j: (qh >> j) & 1
    assert decode(blk(d + np.float16(-1).tobytes() + qh.to_bytes(4, "little") + nib), Q5_1).tolist() == [(j | bit(j) << 4) / 2 - 1 for j in range(16)] + [((15 - j) | bit(j + 16) << 4) / 2 - 1 for j in range(16)]
    kquants.selfcheck()  # the decoders of unsloth's files' K-quants and IQ4_XS (lab/kquants.py)
    assert decode(blk(np.array([0x3FC0, 0xC010], dtype="<u2").tobytes()), BF16).tolist() == [1.5, -2.25]  # the top halves of f32 1.5, -2.25
    assert decode(blk(np.array([1.5, -2.25], dtype="<f2").tobytes()), F16).tolist() == [1.5, -2.25]
    x = torch.tensor([1.0, -0.5, 0.25, 1 / 254] + [0.0] * 28)  # 0.5 = 63.5/127: rounds to even 64; 1/254 to 0
    assert q8(x).tolist() == [c * np.float32(np.float16(np.float32(1) / 127)) for c in [127.0, -64.0, 32.0, 0.0] + [0.0] * 28]

    # the hash constants, rebuilt the way transformers derives them (seed 1234, vocabulary 248,320)
    mask = (1 << 64) - 1
    def splitmix(v):
        v = (v + 0x9E3779B97F4A7C15) & mask
        v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & mask
        v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & mask
        return (v ^ (v >> 31)) & mask
    half = ((1 << 63) - 1) // 248320 // 2
    mult = [2 * (splitmix((1234 + 0x9E3779B97F4A7C15 * (i + 1)) & mask) % half) + 1 for i in range(3)]
    assert mult == [23703573157769, 20109073645365, 8052911324071], mult
    primes, n = [], 20_000_000 - 1
    while len(primes) < 16:
        n += 1
        if all(n % k for k in range(2, math.isqrt(n) + 1)):
            primes.append(n)
    assert primes == [20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077, 20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171], primes
    assert max(mult) * 248319 < 1 << 63  # no product wraps

    # the n-gram context: a reset token cuts what is before it, the start reads as the reset token
    m = Qwen4.__new__(Qwen4)
    m.mult, m.sizes, m.offsets, m.reset = mult, primes, [sum(primes[:i]) for i in range(16)], 248044
    R = 248044
    seq = [5, 7, R, 9, 11]
    want = [(5, R, R), (7, 5, R), (R, 7, 5), (9, R, R), (11, 9, R)]  # (c0, c1, c2) per position
    rows = m.ngram_rows(seq, [R, R])
    for (c0, c1, c2), got in zip(want, rows):
        h2 = (c0 * mult[0]) ^ (c1 * mult[1])
        assert got == [(h2 if i < 8 else h2 ^ (c2 * mult[2])) % primes[i] + m.offsets[i] for i in range(16)]
    assert m.ngram_rows(seq[3:], seq[1:3]) == rows[3:]  # a segment carries its two tokens before

    # RoPE: dims 0..63 turn in pairs (i, i + 32) by p * 1e7^(-i/32), the rest stay
    v = torch.randn(3, 2, 128)
    r = rope(v, torch.tensor([0, 1, 5]), 1e7)
    assert torch.equal(r[0], v[0]) and torch.equal(r[..., 64:], v[..., 64:])
    th = 5 * 1e7 ** (-3 / 32)
    assert abs(r[2, 1, 3].item() - (v[2, 1, 3].item() * math.cos(th) - v[2, 1, 35].item() * math.sin(th))) < 1e-5

    # the indexer: below the budget every position up to the token's own is read
    m.block, m.idx_budget, m.base = 4, 2048, 1e7
    m.cache = {f"blk.0.indexer.{n}.weight": w for n, w in (("q_proj", torch.randn(512, 16)), ("q_norm", torch.ones(1, 128)), ("k_proj", torch.randn(128, 16)), ("k_norm", torch.ones(1, 128)))}
    m.tensors, m.like_llama_cpu = {n: ([], F32) for n in m.cache}, False
    h = torch.randn(11, 16)
    assert torch.equal(m.select(0, h, {}, torch.arange(11)), torch.tril(torch.ones(11, 11, dtype=torch.bool)))
    m.idx_budget = 4  # one block of 4 plus the tail
    sel = m.select(0, h, {}, torch.arange(11))
    assert sel.sum(1).tolist() == [1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7] and not torch.triu(sel, 1).any()
    st = {}
    m.select(0, h[:6], st, torch.arange(6))
    assert torch.equal(m.select(0, h[6:], st, torch.arange(6, 11)), sel[6:])  # a later segment sees the same blocks
    print("selfcheck: decoders, hash constants, n-gram context, RoPE, indexer: all as docs/qwen4exp.md says")


if __name__ == "__main__":
    commands = {"selfcheck": selfcheck, "tokens": tokens, "run": run, "compare": compare, "same": same}
    commands.update({"expert-check": expert_check, "model-check": model_check, "warm": warm})
    commands[sys.argv[1]](*sys.argv[2:])
