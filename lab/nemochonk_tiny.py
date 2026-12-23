"""Write a tiny NemoChonk-Nano-shaped GGUF (llama.cpp arch nemochonk) with random weights, for cross-checks.

    python -I lab/nemochonk_tiny.py LLAMA_CPP_DIR OUT.gguf [--seed N] [--pattern M,M-,ME,*E,ME,*E] [--type f32|f16|q8_0]
        [--experts N] [--used N] [--top-k N] [--decay-min X]

What llama.cpp's loader requires of the real model is kept (src/models/nemochonk.cpp, load_arch_hparams): a GDP state
of 128 (qk heads of 128 values), 64 values a value head, three updates a token (Householder steps), a convolution of 4,
3 residual streams, one shared expert, sigmoid routing, one KV head on the attention layers. Width, heads, experts,
the latent and the vocabulary are small. Experts are MXFP4, as in the real files: random 4-bit codes and random block
exponents around 2^-6, packed as ggml's block_mxfp4 (one e8m0 byte, then 16 bytes: code j in the low nibble of byte j,
code j + 16 in its high nibble). The stream weights are written as the converter writes them, sigmoid already applied
(read), 2 sigmoid (write) and diag(1 - 0.1 sigmoid(-r)) (the mix), and A as -exp(A_log).
"""
import argparse, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("llama"); ap.add_argument("out")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--chat", action="store_true", help="the chat format's special tokens and the real pre-tokenizer, for `engine lite serve`")
ap.add_argument("--pattern", default="M,M-,ME,*E,ME,*E")
ap.add_argument("--width", type=int, default=256)
ap.add_argument("--gdp-heads", type=int, default=2)
ap.add_argument("--heads", type=int, default=4)
ap.add_argument("--head-dim", type=int, default=64)
ap.add_argument("--idx-heads", type=int, default=2)
ap.add_argument("--idx-dim", type=int, default=32)
ap.add_argument("--top-k", type=int, default=4)
ap.add_argument("--experts", type=int, default=16)
ap.add_argument("--used", type=int, default=4)
ap.add_argument("--latent", type=int, default=128)
ap.add_argument("--ff", type=int, default=256)
ap.add_argument("--ff-exp", type=int, default=128)
ap.add_argument("--vocab", type=int, default=512)
ap.add_argument("--type", default="f32")
ap.add_argument("--decay-min", type=float, default=None)
ap.add_argument("--bias-space", default="score")
ap.add_argument("--exp-type", default="mxfp4", help="mxfp4, or f32 to tell the format from the graph")
ap.add_argument("--mtp", action="store_true", help="a drafting block (MTP) after the others, as the converter writes it")
a = ap.parse_args()
sys.path.insert(0, a.llama + "/gguf-py")
import gguf

rng = np.random.default_rng(a.seed)
blocks = a.pattern.split(",")
NL = len(blocks)
if a.mtp:
    blocks = blocks + ["*E"]
W, HG, HQ, HD = a.width, a.gdp_heads, a.heads, a.head_dim
DS, DV, R, K = 128, 64, 3, 4
E, LAT, FE, FF = a.experts, a.latent, a.ff_exp, a.ff
w = gguf.GGUFWriter(a.out, "nemochonk")
w.add_block_count(len(blocks))
if a.mtp:
    w.add_nextn_predict_layers(1)
w.add_context_length(8192)
w.add_embedding_length(W)
w.add_feed_forward_length([FF if b.endswith("-") else 0 for b in blocks])
w.add_head_count(HQ)
w.add_head_count_kv([0 if b.startswith("M") else 1 for b in blocks])
w.add_key_length(HD)
w.add_value_length(HD)
w.add_layer_norm_rms_eps(1e-5)
w.add_layer_norm_eps(1e-6)
w.add_expert_count(E)
w.add_expert_used_count(a.used)
w.add_expert_shared_count(1)
w.add_expert_feed_forward_length([FE if b.endswith("E") else 0 for b in blocks])
w.add_expert_weights_scale(3.16)
w.add_expert_weights_norm(True)
w.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
w.add_moe_latent_size(LAT)
w.add_indexer_head_count(a.idx_heads)
w.add_indexer_key_length(a.idx_dim)
w.add_indexer_top_k(a.top_k)
w.add_ssm_conv_kernel(K)
w.add_ssm_group_count(HG)
w.add_ssm_state_size(DS)
w.add_ssm_time_step_rank(HG)
w.add_ssm_inner_size(HG * DV)
w.add_router_bias_space(a.bias_space)
if a.decay_min is not None:
    w.add_ssm_decay_min(a.decay_min)
w.add_hyper_connection_count(3)
w.add_vocab_size(a.vocab)
# A byte-level vocabulary, as lab/glm_tiny.py's: the engine is fed token ids, so the tokenizer only has to load.
bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + list(range(ord("\xae"), ord("\xff") + 1))
cs = bs[:]; n = 0
for b in range(256):
    if b not in bs:
        bs.append(b); cs.append(256 + n); n += 1
byte_tok = {b: chr(c) for b, c in zip(bs, cs)}
tokens = [byte_tok[b] for b in range(256)] + ["\u0120\u0120"] + [f"<x{i}>" for i in range(a.vocab - 257)]
types = [1] * a.vocab
SPECIALS = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[TOOL_CALLS]", "[ARGS]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[THINK]", "[/THINK]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"]
if a.chat:  # the format's tokens in place of the first extra ones, control tokens as the real vocabulary's
    for i, t in enumerate(SPECIALS):
        tokens[257 + i], types[257 + i] = t, 3
w.add_tokenizer_model("gpt2")
w.add_tokenizer_pre("tekken" if a.chat else "default")
w.add_token_list(tokens)
w.add_token_types(types)
w.add_token_merges(["\u0120 \u0120"])
w.add_bos_token_id(tokens.index("<s>") if a.chat else 0)
w.add_eos_token_id(tokens.index("</s>") if a.chat else 1)
if a.chat:
    w.add_add_bos_token(True)

qtype = {"f32": gguf.GGMLQuantizationType.F32, "f16": gguf.GGMLQuantizationType.F16, "q8_0": gguf.GGMLQuantizationType.Q8_0}[a.type]

def put(name, x, force32=False):
    x = np.ascontiguousarray(x, dtype=np.float32)
    if force32 or qtype == gguf.GGMLQuantizationType.F32 or x.ndim == 1:
        w.add_tensor(name, x)
    elif qtype == gguf.GGMLQuantizationType.F16:
        w.add_tensor(name, x.astype(np.float16))
    else:
        q = gguf.quants.quantize(x, qtype)
        w.add_tensor(name, q, raw_shape=q.shape, raw_dtype=qtype)

def mat(name, *shape, scale=None, force32=False):
    fan = shape[-1]
    put(name, rng.standard_normal(shape) * (scale if scale is not None else 1.0 / np.sqrt(fan)), force32)

def norm(name, n, bias=False):
    w.add_tensor(name, (1.0 + 0.1 * rng.standard_normal(n)).astype(np.float32))
    if bias:
        w.add_tensor(name.replace(".weight", ".bias"), (0.05 * rng.standard_normal(n)).astype(np.float32))

def mxfp4(name, experts, rows, cols):
    # Scales near 1 / sqrt(cols): kvalues run to 12, and e8m0 half is 2^(e - 128).
    target = np.log2(1.0 / np.sqrt(cols) / 3.0) + 128
    e = np.clip(np.round(target + rng.integers(-1, 2, size=(experts, rows, cols // 32))), 2, 254).astype(np.uint8)
    q = rng.integers(0, 256, size=(experts, rows, cols // 32, 16), dtype=np.uint8)
    raw = np.concatenate([e[..., None], q], axis=-1).reshape(experts, rows, cols // 32 * 17)
    w.add_tensor(name, raw, raw_shape=raw.shape, raw_dtype=gguf.GGMLQuantizationType.MXFP4)

def stream(name, kind):
    logit = rng.standard_normal(3).astype(np.float32)
    if kind == "read":
        x = 1 / (1 + np.exp(-logit))
    elif kind == "write":
        x = 2 / (1 + np.exp(-logit))
    else:
        x = np.diag(1 - 0.1 / (1 + np.exp(logit)))
    w.add_tensor(name, np.ascontiguousarray(x, dtype=np.float32))

mat("token_embd.weight", a.vocab, W, scale=1.0)
norm("output_norm.weight", W)
mat("output.weight", a.vocab, W)
stream("hc_head_read.weight", "read")
for il, b in enumerate(blocks):
    p = f"blk.{il}."
    draft = il >= NL
    norm(p + "attn_norm.weight", W)
    if draft:
        mat(p + "nextn.eh_proj.weight", W, 2 * W)
        norm(p + "nextn.enorm.weight", W)
        norm(p + "nextn.hnorm.weight", W)
        norm(p + "nextn.shared_head_norm.weight", W)
    else:
        stream(p + "hc_attn_read.weight", "read")
        stream(p + "hc_attn_write.weight", "write")
        stream(p + "hc_attn_mix.weight", "mix")
    if b.startswith("M"):
        D, V = DS * HG, DV * HG
        mat(p + "attn_q.weight", D, W)
        mat(p + "attn_k.weight", D * R, W)
        mat(p + "attn_v.weight", V * R, W)
        mat(p + "attn_output.weight", W, V)
        mat(p + "attn_gate.weight", V, W)
        put(p + "ssm_conv1d.weight", 0.5 * rng.standard_normal((D + R * (D + V), K)), force32=True)
        mat(p + "ssm_alpha.weight", HG, W)
        mat(p + "ssm_beta.weight", HG * R, W)
        w.add_tensor(p + "ssm_a.weight", (-np.exp(0.5 * rng.standard_normal(HG))).astype(np.float32))
        w.add_tensor(p + "ssm_dt.bias", (0.5 * rng.standard_normal(HG)).astype(np.float32))
        norm(p + "ssm_norm.weight", V)
    else:
        mat(p + "attn_q.weight", HQ * HD, W)
        mat(p + "attn_k.weight", HD, W)
        mat(p + "attn_v.weight", HD, W)
        mat(p + "attn_output.weight", W, HQ * HD)
        norm(p + "indexer.q_norm.weight", W, bias=True)
        norm(p + "indexer.k_norm.weight", a.idx_dim, bias=True)
        mat(p + "indexer.attn_q_b.weight", a.idx_dim * a.idx_heads, W)
        mat(p + "indexer.attn_k.weight", a.idx_dim, W)
        mat(p + "indexer.proj.weight", a.idx_heads, W)
    if len(b) == 1:
        continue
    norm(p + "ffn_norm.weight", W)
    if not draft:
        stream(p + "hc_ffn_read.weight", "read")
        stream(p + "hc_ffn_write.weight", "write")
        stream(p + "hc_ffn_mix.weight", "mix")
    if b.endswith("-"):
        mat(p + "ffn_up.weight", FF, W)
        mat(p + "ffn_down.weight", W, FF)
    else:
        if not draft:
            stream(p + "hc_moe_read.weight", "read")
        norm(p + "ffn_pre_exp_norm.weight", W)
        mat(p + "ffn_gate_inp.weight", E, W, scale=2.0 / np.sqrt(W), force32=True)
        w.add_tensor(p + "exp_probs_b.bias", (0.05 * rng.standard_normal(E)).astype(np.float32))
        mat(p + "ffn_latent_down.weight", LAT, W)
        mat(p + "ffn_latent_up.weight", W, LAT)
        norm(p + "ffn_routed_norm.weight", LAT)
        if a.exp_type == "mxfp4":
            mxfp4(p + "ffn_up_exps.weight", E, FE, LAT)
            mxfp4(p + "ffn_down_exps.weight", E, LAT, FE)
        else:
            mat(p + "ffn_up_exps.weight", E, FE, LAT, force32=True)
            mat(p + "ffn_down_exps.weight", E, LAT, FE, force32=True)
        mat(p + "ffn_up_shexp.weight", FE, W)
        mat(p + "ffn_down_shexp.weight", W, FE)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print("wrote", a.out)
