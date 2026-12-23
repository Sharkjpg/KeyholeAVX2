"""Write a tiny GLM-4.7-Flash-shaped GGUF (llama.cpp arch deepseek2) with random weights, for cross-checks.

    python -I lab/glm_tiny.py LLAMA_CPP_DIR OUT.gguf [--seed N] [--layers N] [--experts N] [--type f32|f16|q8_0] [--nextn 1] [--kb32]
The per-head MLA sizes are the real model's (kv_lora 512, nope 192, rope 64, v 256); width, heads, experts and the
vocabulary are small. One dense layer first, as the real model; an MTP block is optional (--nextn 1).
"""
import argparse, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("llama"); ap.add_argument("out")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--chat", action="store_true", help="the chat format's special tokens and the real pre-tokenizer, for `engine lite serve`")
ap.add_argument("--layers", type=int, default=3)
ap.add_argument("--experts", type=int, default=8)
ap.add_argument("--used", type=int, default=4)
ap.add_argument("--width", type=int, default=256)
ap.add_argument("--heads", type=int, default=2)
ap.add_argument("--q-rank", type=int, default=256)
ap.add_argument("--ff", type=int, default=512)
ap.add_argument("--ff-exp", type=int, default=256)
ap.add_argument("--vocab", type=int, default=512)
ap.add_argument("--nextn", type=int, default=0)
ap.add_argument("--type", default="f32")
ap.add_argument("--kb32", action="store_true", help="keep attn_k_b and attn_v_b in F32")
a = ap.parse_args()
sys.path.insert(0, a.llama + "/gguf-py")
import gguf

rng = np.random.default_rng(a.seed)
KV, NOPE, ROPE, V = 512, 192, 64, 256
W, H, QR, FF, FE, E = a.width, a.heads, a.q_rank, a.ff, a.ff_exp, a.experts
NL = a.layers
w = gguf.GGUFWriter(a.out, "deepseek2")
w.add_block_count(NL + a.nextn)
w.add_context_length(4096)
w.add_embedding_length(W)
w.add_feed_forward_length(FF)
w.add_head_count(H)
w.add_head_count_kv(1)
w.add_rope_freq_base(1000000.0)
w.add_layer_norm_rms_eps(1e-5)
w.add_expert_used_count(a.used)
w.add_leading_dense_block_count(1)
w.add_vocab_size(a.vocab)
w.add_q_lora_rank(QR)
w.add_kv_lora_rank(KV)
w.add_key_length(KV + ROPE)
w.add_value_length(KV)
w.add_key_length_mla(NOPE + ROPE)
w.add_value_length_mla(V)
w.add_expert_feed_forward_length(FE)
w.add_expert_count(E)
w.add_expert_shared_count(1)
w.add_expert_weights_scale(1.8)
w.add_expert_weights_norm(True)
w.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
w.add_rope_dimension_count(ROPE)
if a.nextn:
    w.add_nextn_predict_layers(a.nextn)
# A byte-level vocabulary: the 256 bytes as GPT-2 writes them, then plain extra tokens.
bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + list(range(ord("\xae"), ord("\xff") + 1))
cs = bs[:]; n = 0
for b in range(256):
    if b not in bs:
        bs.append(b); cs.append(256 + n); n += 1
byte_tok = {b: chr(c) for b, c in zip(bs, cs)}
tokens = [byte_tok[b] for b in range(256)] + ["\u0120\u0120"] + [f"<x{i}>" for i in range(a.vocab - 257)]
types = [1] * a.vocab
SPECIALS = ["[gMASK]", "<sop>", "<|system|>", "<|user|>", "<|assistant|>", "<|observation|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>", "<tool_response>", "</tool_response>", "<|endoftext|>"]
if a.chat:  # the format's tokens in place of the first extra ones, control tokens as the real vocabulary's
    for i, t in enumerate(SPECIALS):
        tokens[257 + i], types[257 + i] = t, 3
w.add_tokenizer_model("gpt2")
w.add_tokenizer_pre("glm4" if a.chat else "default")
w.add_token_list(tokens)
w.add_token_types(types)
w.add_token_merges(["\u0120 \u0120"])
w.add_bos_token_id(tokens.index("[gMASK]") if a.chat else 0)
w.add_eos_token_id(tokens.index("<|endoftext|>") if a.chat else 1)

qtype = {"f32": gguf.GGMLQuantizationType.F32, "f16": gguf.GGMLQuantizationType.F16, "q8_0": gguf.GGMLQuantizationType.Q8_0}[a.type]

def mat(name, *shape, scale=None, norm=False, force32=False):
    if norm:
        x = (1.0 + 0.1 * rng.standard_normal(shape)).astype(np.float32)
    else:
        fan = shape[-1]
        x = (rng.standard_normal(shape) * (scale if scale is not None else 1.0 / np.sqrt(fan))).astype(np.float32)
    if norm or force32 or qtype == gguf.GGMLQuantizationType.F32 or x.ndim == 1:
        w.add_tensor(name, x)
    elif qtype == gguf.GGMLQuantizationType.F16:
        w.add_tensor(name, x.astype(np.float16))
    else:
        q = gguf.quants.quantize(x, qtype)
        w.add_tensor(name, q, raw_shape=q.shape, raw_dtype=qtype)

mat("token_embd.weight", a.vocab, W, scale=1.0)
mat("output_norm.weight", W, norm=True)
mat("output.weight", a.vocab, W)
for il in range(NL + a.nextn):
    p = f"blk.{il}."
    mat(p + "attn_norm.weight", W, norm=True)
    mat(p + "attn_q_a_norm.weight", QR, norm=True)
    mat(p + "attn_kv_a_norm.weight", KV, norm=True)
    mat(p + "attn_q_a.weight", QR, W)
    mat(p + "attn_q_b.weight", H * (NOPE + ROPE), QR)
    mat(p + "attn_kv_a_mqa.weight", KV + ROPE, W)
    mat(p + "attn_k_b.weight", H, KV, NOPE, force32=a.kb32)
    mat(p + "attn_v_b.weight", H, V, KV, force32=a.kb32)
    mat(p + "attn_output.weight", W, H * V)
    mat(p + "ffn_norm.weight", W, norm=True)
    if il < 1:
        mat(p + "ffn_gate.weight", FF, W)
        mat(p + "ffn_up.weight", FF, W)
        mat(p + "ffn_down.weight", W, FF)
    else:
        mat(p + "ffn_gate_inp.weight", E, W, scale=2.0 / np.sqrt(W), force32=True)
        b = (0.05 * rng.standard_normal(E)).astype(np.float32)
        w.add_tensor(p + "exp_probs_b.bias", b)
        mat(p + "ffn_gate_exps.weight", E, FE, W)
        mat(p + "ffn_up_exps.weight", E, FE, W)
        mat(p + "ffn_down_exps.weight", E, W, FE)
        mat(p + "ffn_gate_shexp.weight", FE, W)
        mat(p + "ffn_up_shexp.weight", FE, W)
        mat(p + "ffn_down_shexp.weight", W, FE)
    if il >= NL:
        mat(p + "nextn.eh_proj.weight", W, 2 * W)
        mat(p + "nextn.enorm.weight", W, norm=True)
        mat(p + "nextn.hnorm.weight", W, norm=True)
        mat(p + "nextn.shared_head_norm.weight", W, norm=True)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print("wrote", a.out)
