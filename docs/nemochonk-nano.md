# NemoChonk-Nano

Mistral AI's NemoChonk-Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) as the engine reads it: 95B weights, 7B of
them a token, a hybrid of recurrent Gated DeltaProduct mixers, attention with DSA's sparse indexer and a latent MoE. What
runs today is its exact path on the CPU (`engine/src/nemochonk.rs`), MXFP4's decode in the products every CPU path
shares (`engine/src/glm4lite/mat.rs`), and the commands `engine nemo info` and `engine nemo run`; its tokenizer, the
GPU's pass, the tiers, the drafts and the server are not written yet ("What is not done", below). The record of what
was run is [results/nemochonk-nano.md](../results/nemochonk-nano.md).

## The model, as its params and llama.cpp have it

From `params.json` (read 2026-12-23) and llama.cpp's converter and graph (ggml-org `5c9cd37`, 2026-12-22, which holds
PR #35028, merged as `80ca635`, its drafting head #35052, `3ea58b1`, and the recurrent state's rollback #35206,
`67c5ad3`):

| | |
|---|---|
| blocks | `hybrid_layer_pattern` of 72 Megatron layers, cut by the converter (`[M*][-E]?`) into 40 blocks: 8 GDP mixers alone, 4 GDP + a dense feed-forward, 20 GDP + MoE, 8 attention + MoE; one more block, the drafting head (MTP, attention + MoE), where the file carries it |
| width, vocabulary | 3,072; 262,144 (Mistral's tekken), embeddings not tied |
| GDP (Gated DeltaProduct) | 24 heads, queries and keys of 128, values of 64, 3 updates a token (`num_householder` 3), a convolution of 4, decay by softplus with no floor (`lower_bound` null), a gate on the output |
| attention | 16 heads of 256, one KV head, no rotation (NoPE); DSA's indexer: 4 heads of 128, top 2,048 positions, LayerNorm eps 1e-6 |
| MoE | 512 experts of 4,096 in a latent of 768, 10 a token, one shared expert; sigmoids with a bias on the score (`router_bias_space` score), normalized, times 3.16; relu(16 tanh(v / 16))^2 |
| residual | 3 streams (`wide_residual`, `max_forget` 0.1) |
| context | 1,048,576 positions |

**The streams' weights are stored as used**: the converter applies their sigmoids once (read = sigmoid, write =
2 sigmoid, the mix diag(1 - 0.1 sigmoid(-retention)), A = -exp(A_log)), so the file's numbers are the graph's.
**GDP's keys and values are stored update-major** (`_reorder_updates`: all heads of update 0, then update 1, ...), and
the convolution's channels in the same order. **The experts are MXFP4** in the converter's output (from the
checkpoint's fp8), a packing whose decode is exact in f32 (`mat.rs`'s header); other GGUFs may repack them.

## The exact path

`Nemo::run` computes a run of tokens as llama.cpp's graph does (the module's header lists the steps and the order of
operations every product, norm, recurrence and sum keeps), in f32 from the weights as ggml dequantizes them. A batch
gives every position the bits of a single step, the AVX-512, AVX2 and plain paths give the same bits, and a state
taken before a draft and restored gives the bits of a run that never drafted (`nemochonk/tests.rs`;
`results/nemochonk-nano.md`). Its commands:

```
engine nemo info MODEL.gguf                     # the settings, the blocks, the packings by kind (every part of a split file)
engine nemo run MODEL.gguf TOKENS.bin OUT.bin [--batch N] [--picks PICKS.bin] [--kept KEPT.bin]
engine glm compare A.bin B.bin 262144            # two runs: largest difference, KL, the most likely tokens
engine glm picks A.bin B.bin 28 10               # two runs' picks
python -I lab/nemochonk.py run MODEL.gguf TOKENS.bin OUT.bin [--picks PICKS.bin] [--sparse S.bin] [--like-llama-cpu]
```

**The indexer's choice of 2,048** is the one ggml's CPU makes: its `top_k` is `std::partial_sort` of the positions by
score, and which of equal scores stay is the order of libstdc++'s heap, not a rule of positions. The indexer's ReLU
makes exact ties common (a score of 0 wherever every head's product is negative): on the small models of the record,
129 and 178 of 592 choices had a tie at the edge, and with the experts in F32 the logits are llama.cpp's to a KL of
2.3e-13, which a tie decided otherwise would not leave. `top_k_set` copies the heap
(`__make_heap`, `__adjust_heap`, `__push_heap`, `__heap_select`, bits/stl_heap.h and bits/stl_algo.h) and a test holds
it to a second transcription on 300 rows of tied scores. llama.cpp on another backend (Vulkan, CUDA) sorts
otherwise; the records here are its CPU's.

**Against llama.cpp on a packed file** the distance is llama.cpp's own: its CPU rounds the input of every product with
an MXFP4 (or Q8_0, Q4_0, K-quant) matrix to 8 bits (ggml-cpu `vec_dot_mxfp4_q8_0`), so on MXFP4 experts it is not a
32-bit reference. On the small model with MXFP4 experts that put llama.cpp at a KL of 5.2e-3 from the exact path, 276 of
300 most likely tokens the same; the lab with that rounding copied (`--like-llama-cpu`) is llama.cpp's to a KL of
1.8e-7, farther than llama.cpp's own batch is from its own steps (4.8e-8) only by the rounding's flips. With the experts
in F32 the exact path is llama.cpp's to 3.9e-6, a KL of 2.3e-13, 300 of 300, as close as llama.cpp's batch is to its
own steps. The gate on a real file is therefore the lab's 32-bit reference (picks the same, a KL of about 1e-9), with
llama.cpp's most likely tokens where neither margin is small.

## What is not done

- **The tokenizer**: llama.cpp's converter writes Mistral's tekken vocabulary (`_set_vocab_mistral`), whose
  pre-tokenizer `engine/src/tokenizer.rs` does not cut yet (it has `qwen35`, `qwen4`, `glm4`; what the real file says
  is for `engine nemo info` and llama.cpp's loader on the PC); the verification script feeds the engine llama.cpp's
  token ids. The chat format
  (Mistral's v15 template, `mistralai-NemoChonk.jinja`) is not written either.
- **The GPU's pass and its kernels**: GDP's recurrence, the indexer, sparse attention and MXFP4's products on the GPU;
  the experts of VRAM there and those of RAM on the CPU at once; the tiers and the moves. At MXFP4 the 28 MoE blocks'
  14,336 experts are 90.2B weights, 47.9 GB, so most of them live in RAM and on the drive on the reference PC
  (16 GB of VRAM, 32 GB of RAM); the plan for that is not written.
- **The drafting head (MTP)**: not written. Drafts copied from the context run on the exact CPU path (`engine nemo
  write`, `engine/src/copydraft.rs`): a refused draft takes the state back (`Nemo::snapshot`, `Nemo::restore`) and the
  kept tokens again, so the text and its logits are the same bits with and without drafts. The head is listed as a file of its own beside
  the model's (`mtp-...-Q8_0.gguf`); this path leaves a head inside the model's file unread.
- **The logit bias space** (`router_bias_space` logit): refused, not checked against llama.cpp.
- **A real file**: nothing of the model was read here; every check of it is in `scripts/verify_glm47_nemochonk.sh
  nemochonk` (`NEMOCHONK=1` to download it; `NEMO_LONG=1` for a prompt past 2,048 positions, where the indexer starts
  to choose).
- **Speed**: the exact path is the reference, not the fast path. On the cloud VM's 4 cores a model of the real block
  widths (width 3,072, 24 GDP heads, 16 attention heads, 10 of 32 experts of 4,096 in 768, 4 blocks) took 12.8 s for 200
  positions against llama.cpp's 1.3 s; on the real model it is TBD on the PC.
