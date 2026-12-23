"""NemoChonk-Nano (Mistral AI, `NemoChonk-Nano-95B-A7B-Preview`), the 32-bit reference: every logit of a run of tokens,
computed in float32 from the weights as ggml dequantizes them (MXFP4 experts included), in the operations and order of
llama.cpp's graph for its `nemochonk` architecture (src/models/nemochonk.cpp, PR #35028, merged as 80ca635):

- three residual streams, all the embedding at first. A sub-layer reads them as rmsnorm(sum_s read_s * stream_s) * norm
  and writes its output u back as stream_s = sum_k mix[s][k] stream_k + write_s * u (read, write and the diagonal mix
  are stored with their sigmoids applied, by the converter).
- 'M' blocks, Gated DeltaProduct (GDP): qkv = [W_q x | W_k x | W_v x] (h*128, then 3 updates of h*128, then 3 of h*64,
  update-major), a causal convolution of 4 over each channel (the 3 inputs before, oldest first), silu. q and each k
  l2-normed (x / sqrt(sum x^2 + 1e-6), as ggml's rms_norm with eps/n). beta = sigmoid(W_beta x) (h*3, update-major).
  g = softplus(W_alpha x + dt_bias) * A (A < 0). Each head's state S (128 x 64, f32) takes the token's 3 updates in
  order: the first decays it by exp(g), then delta_j = (v_j - sum_i S[i][j] k_i) * beta, S[i][j] += k_i delta_j. The
  head's output is sum_i S[i][j] q_i / sqrt(128) after the third (ggml_gated_delta_net with q on the last update only).
  Then times silu(W_gate x), an rmsnorm a head (of 64, eps rms) times ssm_norm, and W_o.
- '*' blocks, MQA with DSA's sparse indexer: q = W_q x (heads of head_dim), one key W_k x, one value W_v x, no rotation;
  the indexer keeps a key LayerNorm(W_ik x) (with bias, eps layer_norm_epsilon) a position, scores every position so far
  as sum_h ReLU(q_h . k_j) * w_h with q = W_iqb LayerNorm(x) and w = W_iproj x / sqrt(dim * heads), and the attention
  sees only its top_k positions (all where there are top_k or fewer; which of equal scores, ggml's CPU heap order:
  `top_k_set`); scores scaled by 1/sqrt(head_dim).
- '-' feed-forwards: down(relu2(up h)); 'E': the router's logits W_gate r, r = rmsnorm(read_moe) * pre_exp_norm, picks
  the `used` largest sigmoid + bias, weighted by the sigmoids, normalized, times expert_weights_scale; each expert
  down(relu2(up z)) of the latent z = W_latent_down r; their weighted sum rmsnormed times routed_norm, W_latent_up, plus
  the shared expert relu2 feed-forward of h. relu2(v) = relu(16 tanh(v / 16))^2.
- the head: rmsnorm(sum_s head_read_s * stream_s) * output_norm, then the output matrix.

    python -I lab/nemochonk.py run MODEL.gguf TOKENS.bin OUT.bin [--f64] [--like-llama-cpu] [--picks PICKS.bin]
            [--sparse SPARSE.bin]
        TOKENS.bin: u32 token ids. OUT.bin: float32 logits a position. --picks: each MoE layer's picks of each position
        (u32). --sparse: each attention layer's kept positions of each position, as a bitmap of u8 a position seen.
        --like-llama-cpu rounds the experts' inputs to Q8_0 first, as llama.cpp's CPU does for an MXFP4 (or Q8_0, Q4_0)
        matrix (ggml-cpu vec_dot_mxfp4_q8_0), to tell that rounding from a fault; the other matrices' rounding is not
        copied, so on a file whose other matrices are packed it is a partial copy.
    python -I lab/nemochonk.py compare A.bin B.bin VOCAB     (lab/glm4lite.py's compare)
    python -I lab/nemochonk.py selfcheck
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf_bytes import header  # noqa: E402
import glm4lite  # noqa: E402

MXFP4 = 39
KVALUES = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], np.float32)


def e8m0_half(e):
    """ggml_e8m0_to_fp32_half: 2^(e - 128), with ggml's bit patterns for e < 2."""
    e = np.asarray(e, np.uint32)
    bits = np.where(e < 2, np.uint32(0x00200000) << e, (e - 1) << 23).astype(np.uint32)
    return bits.view(np.float32)


def top_k_set(score, k):
    """The positions ggml's CPU top_k keeps of a row (ggml-cpu ops.cpp, ggml_compute_forward_top_k_f32): std::partial_sort
    of the indices by score, greater first, as libstdc++ does it: a heap of the first k (std::__make_heap), then each
    later index replaces the heap's top (the least, by the comparison) only where its score is strictly greater
    (std::__heap_select). Which of equal scores stay is that heap's doing, so it is copied, not a rule of index order:
    the indexer's ReLU makes exact ties (a score of 0) common enough to matter."""
    comp = lambda a, b: score[a] > score[b]
    n = len(score)
    first = list(range(k))

    def push(h, hole, top, value):
        parent = (hole - 1) // 2
        while hole > top and comp(h[parent], value):
            h[hole] = h[parent]
            hole = parent
            parent = (hole - 1) // 2
        h[hole] = value

    def adjust(h, hole, length, value):
        top = hole
        child = hole
        while child < (length - 1) // 2:
            child = 2 * (child + 1)
            if comp(h[child], h[child - 1]):
                child -= 1
            h[hole] = h[child]
            hole = child
        if length % 2 == 0 and child == (length - 2) // 2:
            child = 2 * (child + 1)
            h[hole] = h[child - 1]
            hole = child - 1
        push(h, hole, top, value)

    if k >= 2:
        parent = (k - 2) // 2
        while True:
            adjust(first, parent, k, first[parent])
            if parent == 0:
                break
            parent -= 1
    for i in range(k, n):
        if comp(i, first[0]):
            adjust(first, 0, k, i)
    return first


def row_bytes(typ, cols):
    return cols // 32 * 17 if typ == MXFP4 else glm4lite.row_bytes(typ, cols)


def decode(raw, typ):
    if typ != MXFP4:
        return glm4lite.decode(raw, typ)
    b = np.frombuffer(raw, np.uint8).reshape(-1, 17)
    d = e8m0_half(b[:, 0])
    q = b[:, 1:]
    lo, hi = KVALUES[q & 15], KVALUES[q >> 4]
    return (np.concatenate([lo, hi], 1) * d[:, None]).reshape(-1).astype(np.float32)


class Model:
    def __init__(self, path, dtype=np.float32, like_llama_cpu=False):
        self.like = like_llama_cpu
        self.meta, self.tensors = header(path)
        self.map = np.memmap(path, np.uint8, mode="r")
        self.dt = dtype
        m = self.meta
        if m["general.architecture"] != "nemochonk":
            raise SystemExit(f"{path}: architecture {m['general.architecture']}, not nemochonk")
        k = lambda s, d=None: m.get("nemochonk." + s, d)
        self.nextn = k("nextn_predict_layers", 0)
        self.layers = k("block_count") - self.nextn
        self.width = k("embedding_length")
        self.heads = k("attention.head_count")
        self.hd = k("attention.key_length")
        arr = lambda v: list(v) if isinstance(v, (list, tuple)) else [v] * k("block_count")
        self.kv = arr(k("attention.head_count_kv"))
        self.ff = arr(k("feed_forward_length"))
        self.ffe = arr(k("expert_feed_forward_length"))
        self.used = k("expert_used_count")
        self.scale = k("expert_weights_scale", 0.0)
        self.norm_w = k("expert_weights_norm", False)
        self.bias_logit = k("router_bias_space") == "logit"
        self.eps = k("attention.layer_norm_rms_epsilon")
        self.ln_eps = k("attention.layer_norm_epsilon")
        self.ih = k("attention.indexer.head_count")
        self.idim = k("attention.indexer.key_length")
        self.top_k = k("attention.indexer.top_k")
        self.gh = k("ssm.group_count")
        self.ds = k("ssm.state_size")
        self.dv = k("ssm.inner_size") // self.gh
        self.decay_min = k("ssm.decay_min", 0.0)
        self.R = 3
        self.vocab = self.tensors["output.weight"][0][1]

    def raw(self, name):
        dims, typ, off, _ = self.tensors[name]
        n = int(np.prod(dims))
        return self.map[off:off + row_bytes(typ, dims[0]) * (n // dims[0])], typ, dims

    def w(self, name):
        raw, typ, dims = self.raw(name)
        return decode(raw, typ).reshape(list(reversed(dims))).astype(self.dt)

    def rms(self, x, w, eps=None):
        x = x.astype(self.dt)
        eps = self.eps if eps is None else eps
        return (x / np.sqrt(np.mean(x.astype(np.float64) ** 2) + eps).astype(self.dt)) * w

    def layernorm(self, x, w, b):
        x = x.astype(self.dt)
        mean = np.mean(x.astype(np.float64))
        y = (x - self.dt(mean)).astype(self.dt)
        var = np.mean(y.astype(np.float64) ** 2)
        return (y / np.sqrt(var + self.ln_eps).astype(self.dt)) * w + b

    def relu2(self, v):
        c = self.dt(16) * np.tanh(v / self.dt(16))
        return np.maximum(c, 0) ** 2

    def run(self, tokens, picks=None, sparse=None):
        cache = {}

        def W(name):
            # Every matrix is decoded once and kept, but for the large ones (a real file's fixed weights are some 20 GB
            # in f32): those are decoded again at each use.
            if name in cache:
                return cache[name]
            a = self.w(name)
            if a.nbytes <= 64 << 20:
                cache[name] = a
            return a

        def expert(name, e):
            dims, typ, off, _ = self.tensors[name]
            cols, rows = dims[0], dims[1]
            rb = row_bytes(typ, cols)
            start = off + e * rows * rb
            return decode(self.map[start:start + rows * rb], typ).reshape(rows, cols).astype(dt)

        dt = self.dt
        emb_raw, emb_t, emb_dims = self.raw("token_embd.weight")
        rb = row_bytes(emb_t, emb_dims[0])
        L, H, DS, DV, R = self.layers, self.gh, self.ds, self.dv, self.R
        conv = {}   # layer -> the 3 inputs before, (3, channels)
        state = {}  # layer -> (heads, DS, DV)
        keys, vals, ikeys = {}, {}, {}
        rows = []
        for pos, t in enumerate(tokens):
            x = decode(emb_raw[t * rb:(t + 1) * rb], emb_t).astype(dt)
            streams = np.stack([x, x, x])

            def read(name, norm):
                return self.rms(W(name) @ streams, W(norm))

            def write(mix, wr, u):
                nonlocal streams
                streams = W(mix) @ streams + W(wr)[:, None] * u[None, :]

            for il in range(L):
                p = f"blk.{il}."
                cur = read(p + "hc_attn_read.weight", p + "attn_norm.weight")
                routed = read(p + "hc_moe_read.weight", p + "ffn_pre_exp_norm.weight") if p + "hc_moe_read.weight" in self.tensors else None
                if self.kv[il] == 0:
                    qkv = np.concatenate([W(p + "attn_q.weight") @ cur, W(p + "attn_k.weight") @ cur, W(p + "attn_v.weight") @ cur])
                    if il not in conv:
                        conv[il] = np.zeros((3, len(qkv)), dt)
                        state[il] = np.zeros((H, DS, DV), dt)
                    win = np.concatenate([conv[il], qkv[None, :]])  # oldest first
                    conv[il] = win[1:]
                    cw = W(p + "ssm_conv1d.weight")  # channels x 4
                    mixed = np.zeros(len(qkv), dt)
                    for i0 in range(4):
                        mixed = mixed + win[i0] * cw[:, i0]
                    mixed = mixed / (dt(1) + np.exp(-mixed))
                    q = mixed[:H * DS].reshape(H, DS)
                    k = mixed[H * DS:H * DS * (1 + R)].reshape(R, H, DS)
                    v = mixed[H * DS * (1 + R):].reshape(R, H, DV)
                    l2 = lambda a: a / np.sqrt(np.mean(a.astype(np.float64) ** 2, -1, keepdims=True) + 1e-6 / DS).astype(dt) * dt(1 / np.sqrt(DS))
                    q, k = l2(q), l2(k)
                    beta = 1 / (1 + np.exp(-(W(p + "ssm_beta.weight") @ cur))).astype(dt)
                    beta = beta.reshape(R, H)
                    a = W(p + "ssm_alpha.weight") @ cur + W(p + "ssm_dt.bias")
                    g = np.where(a > 20, a, np.log1p(np.exp(a))).astype(dt) * W(p + "ssm_a.weight")
                    if self.decay_min < 0:
                        g = np.clip(g, self.decay_min, 0)
                    out = np.zeros((H, DV), dt)
                    for h in range(H):
                        S = state[il][h]
                        S = S * np.exp(g[h]).astype(dt)
                        for r in range(R):
                            delta = (v[r, h] - k[r, h] @ S) * beta[r, h]
                            S = S + np.outer(k[r, h], delta)
                        state[il][h] = S
                        out[h] = (q[h] @ S) * dt(1 / np.sqrt(DS))
                    gate = W(p + "attn_gate.weight") @ cur
                    out = out.reshape(-1) * (gate / (dt(1) + np.exp(-gate)))
                    out = np.concatenate([self.rms(o, 1) for o in out.reshape(H, DV)]) * W(p + "ssm_norm.weight")
                    u = W(p + "attn_output.weight") @ out
                else:
                    q = (W(p + "attn_q.weight") @ cur).reshape(self.heads, self.hd)
                    keys.setdefault(il, []).append(W(p + "attn_k.weight") @ cur)
                    vals.setdefault(il, []).append(W(p + "attn_v.weight") @ cur)
                    ik = self.layernorm(W(p + "indexer.attn_k.weight") @ cur, W(p + "indexer.k_norm.weight"), W(p + "indexer.k_norm.bias"))
                    ikeys.setdefault(il, []).append(ik)
                    n = pos + 1
                    keep = np.ones(n, bool)
                    if n > self.top_k:
                        iq = (W(p + "indexer.attn_q_b.weight") @ self.layernorm(cur, W(p + "indexer.q_norm.weight"), W(p + "indexer.q_norm.bias"))).reshape(self.ih, self.idim)
                        wts = (W(p + "indexer.proj.weight") @ cur) * dt(1 / np.sqrt(self.idim * self.ih))
                        IK = np.stack(ikeys[il])
                        sc = (np.maximum(iq @ IK.T, 0) * wts[:, None]).sum(0)
                        keep = np.zeros(n, bool); keep[top_k_set(sc.astype(np.float32), self.top_k)] = True
                    if sparse is not None:
                        sparse.append(keep.astype(np.uint8))
                    K, V = np.stack(keys[il]), np.stack(vals[il])
                    heads = []
                    for h in range(self.heads):
                        s = (K @ q[h]) * dt(1 / np.sqrt(self.hd))
                        s = np.where(keep, s, -np.inf)
                        e = np.exp(s - s.max())
                        heads.append((e / e.sum()) @ V)
                    u = W(p + "attn_output.weight") @ np.concatenate(heads)
                write(p + "hc_attn_mix.weight", p + "hc_attn_write.weight", u)
                if p + "ffn_norm.weight" not in self.tensors:
                    continue
                h = read(p + "hc_ffn_read.weight", p + "ffn_norm.weight")
                if routed is None:
                    f = W(p + "ffn_down.weight") @ self.relu2(W(p + "ffn_up.weight") @ h)
                else:
                    logits = W(p + "ffn_gate_inp.weight") @ routed
                    bias = W(p + "exp_probs_b.bias")
                    if self.bias_logit:
                        sel = logits + bias
                    else:
                        probs = dt(1) / (dt(1) + np.exp(-logits))
                        sel = probs + bias
                    probs = dt(1) / (dt(1) + np.exp(-logits))
                    top = np.argsort(-sel, kind="stable")[:self.used]
                    wts = probs[top]
                    if self.norm_w:
                        wts = wts / max(wts.sum(), dt(6.103515625e-5))
                    if self.scale not in (0.0, 1.0):
                        wts = wts * dt(self.scale)
                    if picks is not None:
                        picks.append(top.astype(np.uint32))
                    z = W(p + "ffn_latent_down.weight") @ routed
                    up = lambda e: expert(p + "ffn_up_exps.weight", e)
                    down = lambda e: expert(p + "ffn_down_exps.weight", e)
                    lat = np.zeros(len(z), dt)
                    for e, wt in zip(top, wts):
                        if self.like:
                            lat = lat + (down(e) @ glm4lite.q8_0_round(self.relu2(up(e) @ glm4lite.q8_0_round(z)))) * wt
                        else:
                            lat = lat + (down(e) @ self.relu2(up(e) @ z)) * wt
                    lat = self.rms(lat, W(p + "ffn_routed_norm.weight"))
                    sh = W(p + "ffn_down_shexp.weight") @ self.relu2(W(p + "ffn_up_shexp.weight") @ h)
                    f = sh + W(p + "ffn_latent_up.weight") @ lat
                write(p + "hc_ffn_mix.weight", p + "hc_ffn_write.weight", f)
            xo = self.rms(W("hc_head_read.weight") @ streams, W("output_norm.weight"))
            rows.append((W("output.weight") @ xo).astype(np.float32))
            print(f"position {pos + 1} of {len(tokens)}", file=sys.stderr, flush=True)
        return np.stack(rows)


def selfcheck():
    assert e8m0_half(np.array([0, 1, 2, 127, 128, 254])).tolist() == [2.0 ** -128, 2.0 ** -127, 2.0 ** -126, 0.5, 1.0, 2.0 ** 126]
    b = np.zeros(17, np.uint8); b[0] = 128; b[1:] = np.arange(16, dtype=np.uint8) | (np.arange(16, dtype=np.uint8)[::-1] << 4)
    v = decode(b.tobytes(), MXFP4)
    assert v[:16].tolist() == KVALUES.tolist() and v[16:].tolist() == KVALUES[::-1].tolist(), v
    print("nemochonk selfcheck passed")


def main(argv):
    if argv[:1] == ["run"] and len(argv) >= 4:
        dt = np.float64 if "--f64" in argv else np.float32
        m = Model(argv[1], dt, "--like-llama-cpu" in argv)
        tokens = np.fromfile(argv[2], np.uint32).tolist()
        picks = [] if "--picks" in argv else None
        sparse = [] if "--sparse" in argv else None
        logits = m.run(tokens, picks, sparse)
        logits.astype(np.float32).tofile(argv[3])
        if picks is not None:
            np.stack(picks).astype(np.uint32).tofile(argv[argv.index("--picks") + 1])
        if sparse is not None:
            np.concatenate(sparse).astype(np.uint8).tofile(argv[argv.index("--sparse") + 1])
        print(f"wrote {len(tokens)} positions of {m.vocab} logits to {argv[3]}")
    elif argv[:1] == ["compare"] and len(argv) >= 4:
        glm4lite.compare(argv[1], argv[2], int(argv[3]))
    elif argv[:1] == ["selfcheck"]:
        selfcheck()
    else:
        print(__doc__)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]) or 0)
