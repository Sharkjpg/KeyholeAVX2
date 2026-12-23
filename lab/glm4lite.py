"""GLM-4.7-Flash (Z.ai, `Glm4MoeLiteForCausalLM`), the 32-bit reference: every logit of a run of tokens, computed in
float32 from the weights as ggml dequantizes them, in the operations and order of llama.cpp's graph for the file's
architecture. llama.cpp converts the model to its `deepseek2` architecture (conversion/glm.py, `Glm4MoeLiteModel`), so
the file says `general.architecture = deepseek2`, and the graph is src/models/deepseek2.cpp with MLA absorbed:

- attention: q = W_qb rmsnorm(W_qa h); kvpe = W_kva h, its first kv_lora_rank values rmsnormed (the latent c), its last
  qk_rope values rotated (k_pe, ggml's NORM rope: adjacent pairs). A position's key is [c | k_pe] and its value is c.
  Each head's query is [W_kb q_nope | rope(q_pe)], its scores are scaled by 1/sqrt(qk_nope + qk_rope), its softmax's
  sum of the values is a latent of kv_lora_rank, and W_vb turns that into the head's v_head_dim outputs, W_o the rest.
- the first `leading_dense_block_count` layers: a SwiGLU feed-forward; the others: 64 experts, 4 a token, picked by
  sigmoid(W_gate h) + bias, weighted by the sigmoids alone, normalized to sum 1 and scaled by expert_weights_scale
  (1.8), beside one shared expert; the experts' outputs added in the order of their picks, then the shared one.

    python -I lab/glm4lite.py run MODEL.gguf TOKENS.bin OUT.bin [--f64] [--like-llama-cpu] [--picks PICKS.bin]
        TOKENS.bin: u32 token ids. OUT.bin: float32 logits, a row of the vocabulary's length a position. --f64 computes
        in float64 (to measure how far float32's own rounding moves the reference). --like-llama-cpu rounds the input
        of every product with a Q8_0 or Q4_0 matrix to Q8_0 first, as llama.cpp's CPU backend does (ggml-quants.c
        quantize_row_q8_0: d = max|x| / 127 kept in f16, each value round(x / d)), to tell that rounding from a fault;
        the K-quants' Q8_K rounding is not copied. --picks writes each layer's four picks of each position (u32), the
        routing the engine's picks are held against.
    python -I lab/glm4lite.py compare A.bin B.bin VOCAB [--temperature 1]
        Two runs' logits: the largest difference, the positions whose most likely token differs (with the margins
        of both at those positions, so a tie is seen as one), and the mean KL(A || B).
    python -I lab/glm4lite.py pieces SPLIT.exe OUT.json
        The pre-tokenizer `glm4`'s pieces of every text of lab/qwenfixture.py (its own texts and the repository's
        files in chunks) and of a few more that tell it from `qwen35` (marks, runs of digits), as llama.cpp cuts them:
        SPLIT.exe is a small program built on llama.cpp's src/unicode.cpp that prints `unicode_split_llama3`'s pieces
        (the recipe is in results/glm47-flash.md). OUT.json (engine/fixtures/glm-pieces.json) is what
        `cargo test` holds the engine's `glm_pieces` to.
    python -I lab/glm4lite.py texts LLAMA-TOKENIZE.exe MODEL.gguf OUT.bin
        The same texts as `pieces` (no WikiText, so no pyarrow) cut into tokens by llama.cpp's tool on MODEL's own
        vocabulary, as the engine's sequence files: `engine tokcheck MODEL.gguf OUT.bin` compares the engine's tokenizer.
    python -I lab/glm4lite.py selfcheck

A run of a 17.5 GB file reads every layer's fixed weights and four experts' worth of each layer per position, through a
memory map; on the reference PC that is a few seconds a position (not measured yet).
"""
import json
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf_bytes import header  # noqa: E402
import kquants  # noqa: E402

F32, F16, Q4_0, Q8_0, BF16 = 0, 1, 2, 8, 30
SMALL = {F32: (1, 4), F16: (1, 2), BF16: (1, 2), Q4_0: (32, 18), Q8_0: (32, 34)}


def row_bytes(typ, cols):
    if typ in SMALL:
        n, b = SMALL[typ]
        return cols // n * b
    return cols // 256 * {12: 144, 13: 176, 14: 210, 23: 136, 10: 84, 11: 110, 42: 72, 21: 110, 18: 98, 16: 66, 17: 74,
                          22: 82, 19: 50, 29: 56}[typ]


def decode(raw, typ):
    """ggml's dequantize_row of `raw` (bytes of whole rows), as float32."""
    raw = np.frombuffer(raw, np.uint8)
    if typ == F32:
        return raw.view(np.float32).copy()
    if typ == F16:
        return raw.view(np.float16).astype(np.float32)
    if typ == BF16:
        return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    if typ == Q8_0:
        b = raw.reshape(-1, 34)
        d = b[:, :2].copy().view(np.float16).astype(np.float32)
        return (d * b[:, 2:].view(np.int8).astype(np.float32)).reshape(-1)
    if typ == Q4_0:
        b = raw.reshape(-1, 18)
        d = b[:, :2].copy().view(np.float16).astype(np.float32)
        q = b[:, 2:]
        lo, hi = (q & 15).astype(np.float32) - 8, (q >> 4).astype(np.float32) - 8
        return (d * np.concatenate([lo, hi], 1)).reshape(-1)
    return kquants.dequantize(typ, raw.tobytes())


def q8_0_round(x):
    """x as llama.cpp's CPU backend rounds the input of a product with a Q8_0 or Q4_0 matrix (quantize_row_q8_0_ref)."""
    b = np.asarray(x, np.float32).reshape(-1, 32)
    d = np.abs(b).max(1) / np.float32(127)
    inv = np.where(d > 0, np.float32(1) / np.where(d > 0, d, 1), 0).astype(np.float32)
    q = np.sign(b * inv[:, None]) * np.floor(np.abs(b * inv[:, None]) + np.float32(0.5))  # roundf: halves away from 0
    return (q * d.astype(np.float16).astype(np.float32)[:, None]).reshape(np.shape(x)).astype(np.float32)


class Weight:
    """A matrix (or a stack of the heads' matrices) and its packing, so a product can round its input as llama.cpp's."""

    def __init__(self, a, typ, like):
        self.a, self.typ, self.like = a, typ, like

    def __matmul__(self, x):
        if self.like and self.typ in (Q8_0, Q4_0) and np.shape(x)[-1] % 32 == 0:
            x = q8_0_round(x).astype(self.a.dtype)
        return self.a @ x

    def __getitem__(self, i):
        return Weight(self.a[i], self.typ, self.like)

    def __add__(self, other):
        return other + self.a

    __radd__ = __add__

    def __mul__(self, other):
        return self.a * other

    __rmul__ = __mul__


class Model:
    def __init__(self, path, dtype=np.float32, like_llama_cpu=False):
        self.like = like_llama_cpu
        self.meta, self.tensors = header(path)
        self.map = np.memmap(path, np.uint8, mode="r")
        self.dt = dtype
        m = self.meta
        if m["general.architecture"] != "deepseek2":
            raise SystemExit(f"{path}: architecture {m['general.architecture']}, not deepseek2 (GLM-4.7-Flash's)")
        k = lambda s, d=None: m.get("deepseek2." + s, d)
        self.nextn = k("nextn_predict_layers", 0)
        self.layers = k("block_count") - self.nextn
        self.width = k("embedding_length")
        self.heads = k("attention.head_count")
        self.kv = k("attention.kv_lora_rank")
        self.rope = k("rope.dimension_count")
        self.qk = k("attention.key_length_mla")
        self.nope = self.qk - self.rope
        self.vdim = k("attention.value_length_mla")
        self.used = k("expert_used_count")
        self.dense = k("leading_dense_block_count", 0)
        self.scale = k("expert_weights_scale", 0.0)
        self.norm_w = k("expert_weights_norm", False)
        self.eps = k("attention.layer_norm_rms_epsilon")
        self.base = k("rope.freq_base", 10000.0)
        if k("rope.scaling.type") not in (None, "none") or k("rope.scaling.yarn_log_multiplier") is not None:
            raise SystemExit("this reference has no YaRN, and GLM-4.7-Flash's config has none (rope_scaling null)")
        self.vocab = self.tensors["output.weight"][0][1]

    def raw(self, name):
        dims, typ, off, _ = self.tensors[name]
        n = int(np.prod(dims))
        return self.map[off:off + row_bytes(typ, dims[0]) * (n // dims[0])], typ, dims

    def w(self, name):
        raw, typ, dims = self.raw(name)
        return Weight(decode(raw, typ).reshape(list(reversed(dims))).astype(self.dt), typ, self.like)

    def expert(self, name, e):
        dims, typ, off, _ = self.tensors[name]
        cols, rows = dims[0], dims[1]
        rb = row_bytes(typ, cols)
        start = off + e * rows * rb
        return Weight(decode(self.map[start:start + rows * rb], typ).reshape(rows, cols).astype(self.dt), typ, self.like)

    def rms(self, x, w):
        # ggml_rms_norm: the mean of squares in double on the CPU; the reference rounds it to the computing type.
        x = x.astype(self.dt)
        return (x / np.sqrt(np.mean(x.astype(np.float64) ** 2) + self.eps).astype(self.dt)) * w

    def rope_rows(self, x, pos):
        """ggml's NORM rope of the last dimension of x (pairs 2i, 2i+1), theta = pos * base^(-2i/n) by ggml's running
        product theta_i = theta_(i-1) * base^(-2/n) in float32."""
        n = x.shape[-1]
        theta_scale = np.float32(self.base) ** np.float32(-2.0 / n)
        th, thetas = np.float32(pos), []
        for _ in range(n // 2):
            thetas.append(th)
            th = np.float32(th * theta_scale)
        thetas = np.array(thetas, np.float32)
        c, s = np.cos(thetas).astype(self.dt), np.sin(thetas).astype(self.dt)
        x0, x1 = x[..., 0::2], x[..., 1::2]
        out = np.empty_like(x)
        out[..., 0::2] = x0 * c - x1 * s
        out[..., 1::2] = x0 * s + x1 * c
        return out

    def run(self, tokens, picks=None):
        L = self.layers
        emb_raw, emb_t, emb_dims = self.raw("token_embd.weight")
        rb = row_bytes(emb_t, emb_dims[0])
        keys = [[] for _ in range(L)]  # each position's [c | k_pe]
        out_w = self.w("output.weight")
        out_norm = self.w("output_norm.weight").a
        cache = {}

        def W(name):
            if name not in cache:
                cache[name] = self.w(name)
            return cache[name]

        def V(name):  # a vector: a norm's weights, the router's bias
            return W(name).a

        rows = []
        for pos, t in enumerate(tokens):
            x = decode(emb_raw[t * rb:(t + 1) * rb], emb_t).astype(self.dt)
            for il in range(L):
                p = f"blk.{il}."
                h = self.rms(x, V(p + "attn_norm.weight"))
                q = W(p + "attn_q_b.weight") @ self.rms(W(p + "attn_q_a.weight") @ h, V(p + "attn_q_a_norm.weight"))
                q = q.reshape(self.heads, self.qk)
                kvpe = W(p + "attn_kv_a_mqa.weight") @ h
                c = self.rms(kvpe[:self.kv], V(p + "attn_kv_a_norm.weight"))
                kpe = self.rope_rows(kvpe[self.kv:], pos)
                keys[il].append(np.concatenate([c, kpe]))
                K = np.stack(keys[il])  # positions x (kv + rope)
                kb, vb = W(p + "attn_k_b.weight"), W(p + "attn_v_b.weight")  # heads x kv x nope, heads x v x kv
                qpe = self.rope_rows(q[:, self.nope:], pos)
                heads = []
                for hh in range(self.heads):
                    Q = np.concatenate([kb[hh] @ q[hh, :self.nope], qpe[hh]])
                    s = (K @ Q) * self.dt(1.0 / np.sqrt(self.qk))
                    a = np.exp(s - s.max())
                    a = a / a.sum()
                    heads.append(vb[hh] @ (a @ K[:, :self.kv]))
                x = x + W(p + "attn_output.weight") @ np.concatenate(heads)
                h = self.rms(x, V(p + "ffn_norm.weight"))
                silu = lambda v: v / (self.dt(1) + np.exp(-v))
                if il < self.dense:
                    f = W(p + "ffn_down.weight") @ (silu(W(p + "ffn_gate.weight") @ h) * (W(p + "ffn_up.weight") @ h))
                else:
                    logits = W(p + "ffn_gate_inp.weight") @ h
                    probs = self.dt(1) / (self.dt(1) + np.exp(-logits))
                    sel = probs + V(p + "exp_probs_b.bias") if p + "exp_probs_b.bias" in self.tensors else probs
                    # ggml_argsort_top_k: descending; a tie keeps the lower index first (stable).
                    top = np.argsort(-sel, kind="stable")[:self.used]
                    wts = probs[top]
                    if self.norm_w:
                        wts = wts / max(wts.sum(), self.dt(6.103515625e-5))
                    if self.scale not in (0.0, 1.0):
                        wts = wts * self.dt(self.scale)
                    if picks is not None:
                        picks.append(top.astype(np.uint32))
                    f = np.zeros(self.width, self.dt)
                    for e, wt in zip(top, wts):
                        g = self.expert(p + "ffn_gate_exps.weight", e) @ h
                        u = self.expert(p + "ffn_up_exps.weight", e) @ h
                        f = f + (self.expert(p + "ffn_down_exps.weight", e) @ (silu(g) * u)) * wt
                    sh = W(p + "ffn_down_shexp.weight") @ (silu(W(p + "ffn_gate_shexp.weight") @ h) * (W(p + "ffn_up_shexp.weight") @ h))
                    f = f + sh
                x = x + f
            rows.append((out_w @ self.rms(x, out_norm)).astype(np.float32))
            print(f"position {pos + 1} of {len(tokens)}", file=sys.stderr, flush=True)
        return np.stack(rows)


def compare(a_path, b_path, vocab, temperature=1.0):
    a = np.fromfile(a_path, np.float32).reshape(-1, vocab).astype(np.float64)
    b = np.fromfile(b_path, np.float32).reshape(-1, vocab).astype(np.float64)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    la, lb = a / temperature, b / temperature
    pa = np.exp(la - la.max(1, keepdims=True)); pa /= pa.sum(1, keepdims=True)
    lpa = np.log(pa); lpb = lb - lb.max(1, keepdims=True); lpb = lpb - np.log(np.exp(lpb).sum(1, keepdims=True))
    kl = (pa * (lpa - lpb)).sum(1)
    ta, tb = a.argmax(1), b.argmax(1)
    print(f"{n} positions; largest |difference| {np.abs(a - b).max():.3e} (largest |logit| {np.abs(a).max():.3e}); "
          f"mean KL(A||B) {kl.mean():.3e}, largest {kl.max():.3e}; the same most likely token at {(ta == tb).sum()} of {n}")
    for i in np.nonzero(ta != tb)[0]:
        sa, sb = np.sort(a[i])[::-1], np.sort(b[i])[::-1]
        print(f"  position {i}: A {ta[i]} (margin {sa[0] - sa[1]:.3e}), B {tb[i]} (margin {sb[0] - sb[1]:.3e})")
    return (ta == tb).all()


GLM_TEXTS = [
    "e\u0301t\u00e9 cafe\u0301 na\u00efve",  # a combining mark after a letter: a piece of its own in llama3's split
    "\u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u0941\u0928\u093f\u092f\u093e",  # Devanagari: vowel signs are marks
    "1234567890 12 123 1234 3.14159 0x1F2E3D 2026-12-23",
    "\u0661\u0662\u0663\u0664 \u0967\u0968\u0969\u096a\u096b",  # other scripts' digits
    "It's they're we've I'm you'll he'd IT'S",
    "[gMASK]<sop><|system|>\nYou are a helpful assistant.<|user|>\nhi<|assistant|>\n<think></think>",
    "fn main() {\r\n    println!(\"{}\", 42);\r\n}\n\n\n\t\tx",
    "\u4f60\u597d\uff0c\u4e16\u754c\uff01GLM-4.7-Flash \u662f\u4e00\u4e2a\u6a21\u578b\u3002",
    "\U0001F600\U0001F44D\U0001F3FD \u2764\ufe0f",
    "   leading spaces and trailing   ",
]


def pieces(split_exe, out):
    import subprocess
    lab = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, lab)
    import qwenfixture
    texts = GLM_TEXTS + qwenfixture.TEXTS + qwenfixture.repo_chunks()
    data = b"\0".join(t.encode("utf-8") for t in texts)
    printed = subprocess.run([split_exe], input=data, capture_output=True, check=True).stdout.decode("utf-8")
    rows = [line for line in printed.splitlines() if line.startswith("{")]
    assert len(rows) == len(texts), (len(rows), len(texts))
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("[\n" + ",\n".join(rows) + "\n]\n")
    print(f"{len(texts)} texts ({len(GLM_TEXTS)} of glm4lite.py's own) cut by llama.cpp's llama3 split into {out}")


def texts(tool, model, out):
    import subprocess
    import tempfile
    lab = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, lab)
    import qwenfixture
    decode = qwenfixture.decoder(model)
    all_texts = GLM_TEXTS + qwenfixture.TEXTS + qwenfixture.repo_chunks()
    seqs = []
    with tempfile.TemporaryDirectory() as tmp:
        f = os.path.join(tmp, "text.txt")
        for t in all_texts:
            with open(f, "wb") as fh:
                fh.write(t.encode("utf-8"))
            printed = subprocess.run([tool, "-m", model, "-f", f, "--ids", "--no-bos", "--no-escape", "--log-disable"],
                                     capture_output=True, encoding="utf-8", errors="replace", check=True).stdout
            seqs.append(json.loads([line for line in printed.splitlines() if line.startswith("[")][-1]))
            assert decode(seqs[-1]) == t.encode("utf-8"), f"llama.cpp's tokens do not decode to the text: {t[:80]!r}"
    qwenfixture.write_sequences(out, seqs)
    print(f"{len(all_texts)} texts -> {sum(map(len, seqs))} tokens in {out}; each decodes to its text")


def selfcheck():
    m = Model.__new__(Model)
    m.dt, m.base, m.eps = np.float32, 1000000.0, 1e-5
    v = np.arange(8, dtype=np.float32)
    r = m.rope_rows(v, 0)
    assert (r == v).all(), "rope at position 0 is the identity"
    r = m.rope_rows(np.array([1, 0, 1, 0], np.float32), 1)
    assert abs(r[0] - np.cos(1.0)) < 1e-6 and abs(r[1] - np.sin(1.0)) < 1e-6, r
    b = np.zeros(34, np.uint8); b[:2] = np.frombuffer(np.float16(0.5).tobytes(), np.uint8); b[2:] = np.arange(-16, 16).astype(np.int8).view(np.uint8)
    assert decode(b.tobytes(), Q8_0).tolist() == [x / 2 for x in range(-16, 16)]
    print("glm4lite selfcheck passed")


def main(argv):
    if argv[:1] == ["run"] and len(argv) >= 4:
        dt = np.float64 if "--f64" in argv else np.float32
        m = Model(argv[1], dt, "--like-llama-cpu" in argv)
        tokens = np.fromfile(argv[2], np.uint32).tolist()
        picks = [] if "--picks" in argv else None
        logits = m.run(tokens, picks)
        logits.astype(np.float32).tofile(argv[3])
        if picks is not None:
            np.stack(picks).astype(np.uint32).tofile(argv[argv.index("--picks") + 1])
        print(f"wrote {len(tokens)} positions of {m.vocab} logits to {argv[3]}")
    elif argv[:1] == ["compare"] and len(argv) >= 4:
        t = float(argv[argv.index("--temperature") + 1]) if "--temperature" in argv else 1.0
        compare(argv[1], argv[2], int(argv[3]), t)
    elif argv[:1] == ["pieces"] and len(argv) == 3:
        pieces(argv[1], argv[2])
    elif argv[:1] == ["texts"] and len(argv) == 4:
        texts(argv[1], argv[2], argv[3])
    elif argv[:1] == ["selfcheck"]:
        selfcheck()
    else:
        print(__doc__)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]) or 0)
