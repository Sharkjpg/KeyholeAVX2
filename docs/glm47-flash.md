# GLM-4.7-Flash

Z.ai's GLM-4.7-Flash (`zai-org/GLM-4.7-Flash`, `Glm4MoeLiteForCausalLM`; MIT on its card) as the engine reads it: 30B
weights, 3B of them a token. What runs today is its exact path on the CPU (`engine/src/glm4lite.rs`), its tokenizer's
pre-tokenizer, two GPU kernels checked on a software Vulkan device, and the plan of where its weights would sit; the
GPU's whole pass, the tiers, the drafts and the server are not written yet ("What is not done", below). The record of
what was run is [results/glm47-flash.md](../results/glm47-flash.md).

## The model, as its config and llama.cpp have it

From `config.json` (read 2026-12-23) and llama.cpp's converter and graph (ggml-org `5c9cd37`, 2026-12-22):

| | |
|---|---|
| layers | 47: layer 0 a dense feed-forward of 10,240, layers 1 to 46 of 64 experts of 1,536, 4 a token, beside 1 shared expert; one more layer, the drafting head (`num_nextn_predict_layers` 1) |
| width, vocabulary | 2,048; 154,880, embeddings not tied |
| attention | MLA, 20 heads: `q_lora_rank` 768, `kv_lora_rank` **512**, keys of 192 + 64 (`qk_nope_head_dim`, `qk_rope_head_dim`), values of 256 |
| router | `noaux_tc`: sigmoids, a bias that only picks (`e_score_correction_bias`, `exp_probs_b` in the file), one group (`n_group` 1, `topk_group` 1), weights normalized (`norm_topk_prob`) and times 1.8 (`routed_scaling_factor`) |
| rotation | base 1,000,000, `rope_scaling` null: no YaRN; ggml's NORM rope (adjacent pairs) |
| context | 202,752 positions (`max_position_embeddings`) |

**The file is llama.cpp's `deepseek2` architecture**, not a `glm4_moe_lite` one: llama.cpp's converter writes the model
as DeepSeek-V2 (conversion/glm.py, `Glm4MoeLiteModel(DeepseekV2Model)`, `model_arch = DEEPSEEK2`), with MLA absorbed:
the matrix that makes keys and values from the latent is stored as two, `attn_k_b` ({192, 512, 20}) and `attn_v_b`
({512, 256, 20}). `block_count` counts the drafting head's layer where the file carries it (48), and
`nextn_predict_layers` says so. llama.cpp tells this model's router apart by its shape where the file does not name the
gating (47 or 48 layers and a vocabulary of 154,880: sigmoid; llama-model.cpp, deepseek2's `load_arch_hparams`); the
engine does the same (`Config::of`). unsloth's files are some ten months old (their card, read 2026-12-23), from before
llama.cpp's converter wrote the head; whether they carry it is for `engine glm info` to say on the file.

**What a position keeps** is MLA's latent and rotated key, 576 values a layer: 54,144 bytes a position over the 47
layers in f16, 1.77 GB at 32,768 positions, 10.98 GB at 202,752 (`glm4lite/plan.rs`).

## The tokenizer

`tokenizer.ggml.pre` is `glm4`, which llama.cpp reads as its llama3 regex with `ignore_merges` and no BOS
(llama-vocab.cpp): Qwen's split but that a word is letters alone (a mark is punctuation) and a number is up to three
digits. `engine/src/tokenizer.rs` cuts all 421 texts of `engine/fixtures/glm-pieces.json` as llama.cpp's
`unicode_split_llama3` does. The whole tokenizer on GLM's own vocabulary, and its chat format (`[gMASK]<sop>`,
`<|system|>`, `<|user|>`, `<|assistant|>`, `<think>`, its calls of tools), are not checked here: no file of the model was
read ("What is not done").

## The exact path

`Glm::run` computes a run of tokens as llama.cpp's graph does (the module's header lists the steps and the one order of
operations every product, norm and sum keeps), in f32 from the weights as ggml dequantizes them. A prompt's batch
computes each expert once over the positions that picked it, and gives every position the bits of a single step; the
AVX-512, AVX2 and plain paths give the same bits (`glm4lite/tests.rs`). Its commands:

```
engine glm info MODEL.gguf                                   # the settings, the packings by kind, the plan for 16 + 32 GB
engine glm run MODEL.gguf TOKENS.bin OUT.bin [--batch N] [--picks PICKS.bin]   # every position's logits, and a hash
engine glm compare A.bin B.bin VOCAB                          # two runs: largest difference, KL, the most likely tokens
engine glm picks A.bin B.bin 46 4                             # two runs' picks
python -I lab/glm4lite.py run MODEL.gguf TOKENS.bin OUT.bin [--picks PICKS.bin] [--like-llama-cpu]
```

It is the reference the GPU's kernels are to be held to, and the model's gate on a real file: the picks the same as
the lab's, a KL of about 1e-9 from it, and the most likely tokens llama.cpp's where neither margin is close to a tie.
On the small model of `results/glm47-flash.md` it is llama.cpp's to 2.4e-6, a KL of 9e-14.

**Against llama.cpp on a packed file** the distance is llama.cpp's own: its CPU rounds the input of every product with
a Q8_0 or K-quant matrix to 8 bits, and its KV cache is f16 unless asked for f32 (`-ctk f32 -ctv f32`). On the small
model in Q8_0 that put llama.cpp at a KL of 1.1e-3 from the exact path, with 14 of 300 most likely tokens apart, at
margins of up to 0.22 on llama.cpp's side and 0.82 on the exact path's (`results/glm47-flash.md`; a random model's
logits are flatter than a trained one's); [modes.md](modes.md) has the same rounding on Qwen3.8-Flash-Next at 4e-4
to 3e-2. So "the most likely token llama.cpp's" holds where the margin is not small, and the comparison prints both
margins where it does not.

## Where its weights would sit

By the rule Qwen4-35B-A3B's 4-bit files run by (VRAM: every fixed weight, the keys, a spare, then the hot experts; RAM:
the rest; [architecture.md](architecture.md), "Where the experts sit"), `engine glm info` prints the plan for the file
it is given. The 46 x 64 = 2,944 experts are three matrices of 2,048 x 1,536; at UD-Q4_K_XL's 17.52 GB in all, VRAM of
16 GB, the keys of 32,768 positions (1.77 GB) and the engine's spare of 1.1 GB leave room for most of the experts and RAM
holds the rest; no expert is on the drive. The numbers for the file itself: TBD on the PC (`engine glm info`).

## What is not done

- **The GPU's pass**: the layers on the GPU, the experts of VRAM there and those of RAM on the CPU at once, their
  hand-off, the tiers and the moves (Qwen4's `qwen4/encode.rs`, `cpu_part.rs`, `moves.rs`, `tiers.rs` are written for
  its own layers). The two kernels this model needs that Qwen4 has not, MLA's attention and the sigmoid router
  (`glm4lite/kernels.rs`), are written and checked against the CPU on llvmpipe; llvmpipe does not fuse `fma`, so whether
  their scores are the CPU's to the bit is for the RX 9070 XT to say.
- **Drafts on the GPU, and the drafting head**: drafts copied from the context run on the exact CPU path
  (`engine glm write`, `engine/src/copydraft.rs`: the text and its logits the same bits with and without them), not yet
  on a GPU pass; the drafting head is not written, and stays off by default when it is, as llama.cpp's reports of its
  throughput and repetitions on this model suggest (not read here).
- **The chat format and the server**: GLM's template and its calls of tools; `engine serve` and the app take qwen4exp
  files alone.
- **A real file**: nothing of the model's 17.5 GB was read here; every check of it is in the verification script
  (`scripts/verify_glm47_nemochonk.sh`).
