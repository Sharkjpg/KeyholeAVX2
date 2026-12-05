# A LoRA adapter merged at the load (`KEYHOLE_LORA`)

**Status:** A LoRA adapter merged into the weights as the model loads (`KEYHOLE_LORA`, 2026-11-28): what it merges and refuses, its gate, its distance from the model without it, and its cost. The gate holds with the adapter and nothing changes with it unset; what the adapter does to the model's answers was not tested ("Not tested"). Numbers of the day: [now.md](now.md).

2026-11-28. `KEYHOLE_LORA=FILE` names one LoRA adapter in llama.cpp's GGUF format for adapters, and the engine
merges it into the tensors it names as Qwen3.8-Flash-Next loads: W' = W + (alpha / rank) · B·A, put back into each
tensor's own packing as ggml rounds, so that the load leaves every tensor its bytes, its kernels and its room in
VRAM and only its weights change (`engine/src/lora.rs`). One adapter a start; no switch between requests, no second
adapter, no scale of one's own. This record says what it merges and refuses, its gate, and what it costs.

`MAIN`, `C`, `E`, `PYCPU`, `MFLASH`, `MQ8`, `WARMQ` as in `results/README.md`; and

```
A=$MAIN/models/lora/Qwen3.8-Flash-Next-Abliterated-LoRA/HUIHUI-V2-Qwen3.8-Flash-Next-LoRA-F32.gguf   # the adapter (below)
F8=$C/qwen-fixed8/Qwen3.8-Flash-Next-fixed-Q8_0.gguf                                                  # KEYHOLE_FIXED8's file
W=$C/qwen-engine/warm-wiki-300.bin                                                                    # the gate's warm-up
L=$C/qwen-lora                                                                                        # this record's files
```

## In short

1. **The gate holds with the adapter.** Against the lab's 32-bit reference of the model with the lab's own merge of
   the same adapter: all 2,208 picks the same, KL 3.7e-9, the same top token at 46 of 46, the hash
   `e9f28ab299af01f7` with 3,255 experts in VRAM, a token at a time and as one batch of 46.
2. **The engine's merged tensors are the lab's.** The lab's merged bytes, taken in by `KEYHOLE_FIXED8` in place of
   the merge, give the same hash: `e9f28ab299af01f7` on the 4-bit file, `64126888008857da` on the 8-bit file
   (1,723 experts in VRAM), and with `KEYHOLE_FIXED8`'s own file beside the adapter `300f589e406c9770` both ways.
3. **Unset, nothing changes**: the 4-bit file's gate gives `f6619eb5c28cdb77`, all 2,208 picks, KL 1.3e-9.
4. **The same speed**: a short code reply never waiting, 42.63 tok/s without and 42.38 with it, the GPU's part up to
   the picks 10.00 and 10.01 ms a token; the merge adds 2.1 s to a load of 22 to 26 s.
5. **The distance is of the size the adapter's card gives.** Exact, on the two kept replies: the same most likely
   token at 240 and 238 of 249 positions, KL 2.70e-2 (code) and 1.09e-2 (prose) from the model without it, where a
   run without it is 249 of 249 and 6.3e-12 from its kept run. The card: KLD 0.040 and 93.7% on WikiText-2.
6. `cargo test`: 123 passed, the four new ones the merge, the rounding and each refusal on small adapters made in
   the test. `servecheck` with the adapter set: 27 of 27, as without (it reads no weights).

## The adapter

| | |
|---|---|
| Repository | `nazeshinjite/Qwen3.8-Flash-Next-Abliterated-LoRA`, revision `dee8e0177e4e61efdaa3fb7128c40d6ab7a085d4` |
| File | `HUIHUI-V2-Qwen3.8-Flash-Next-LoRA-F32.gguf`, 2,299,936 bytes, SHA-256 `349022ca699f47205837b45f99e8a372077c0a1428920603d00b3b80bb31ee0f` |
| License | tag "other", `qwen-community-1.0` |
| Header | `general.architecture = qwen4exp`, `general.type = adapter`, `adapter.type = lora`, `adapter.lora.alpha = 1.0` |
| Tensors | 192 in F32, rank 1: the pairs (`.lora_a` [cols, 1], `.lora_b` [1, 2560]) of `blk.N.ffn_down_shexp.weight` in 48 layers, `blk.N.ssm_out.weight` in 36 and `blk.N.attn_output.weight` in 12 |

Its 96 tensors are Q8_0 in both of the model's files ([640, 2560] and [6144, 2560]), the same bytes in each, and
none is a routed expert's. Its card gives, measured by its author with llama-perplexity on a Q5_K_XL file of the
model, 64 × 512 tokens: a KLD of 0.040 from the base on WikiText-2 with the same top token at 93.7%, and 0.038 and
93.7% on the base model's own chat answers. What the adapter does to the model's answers is not this record's
matter: only the merge is.

## What is merged, and what is refused

The merge follows llama.cpp b12675 as its source reads (`src/llama-adapter.cpp`, `src/llama-graph.cpp`,
`ggml/src/ggml-quants.c`, `ggml/src/ggml-impl.h`): the pairs by the suffixes `.lora_a` and `.lora_b`; W [cols, rows],
A [cols, rank] and B [rank, rows], innermost first; the scale alpha / rank, with rank B's first dimension, or 1 where
the file gives no alpha; weight k of row i gains scale · Σ_j B[j, i] · A[k, j], the sum in the order of j, then the
scale, then the add, in f32. A Q8_0 tensor is read as ggml reads it (the f16 scale times each code) and written as
`quantize_row_q8_0_ref` writes it: a block's d = amax / 127, its codes `roundf(x * id)` with id = 1 / d in f32 (x
times the inverse, not x / d), and d stored by the conversion to f16 that rounds to the nearest, ties to even.

The model's tensors but the experts, by packing, in the two files (`lab/gguf_bytes.py`'s `header`), and what the
merge does with each:

| packing | tensors (each layer's unless named) | merged? |
|---|---|---|
| Q8_0, both files | `attn_q`, `attn_k`, `attn_v`, `attn_output`, `attn_qkv_gate`, `ssm_beta_alpha`, `ssm_out`, `ffn_gate_shexp`, `ffn_up_shexp`, `ffn_down_shexp`, `hc_attn_down_inject`, `hc_attn_up`, `output` | yes, requantized |
| Q8_0, both files | `token_embd` | refused: the CPU reads it row by row from the file |
| IQ4_NL in the 4-bit file, Q8_0 in the 8-bit file | `hc_ffn_down_inject`, `hc_ffn_up`, `ple_key`, `ple_value`, `output_hc_down`, `output_hc_up` | in Q8_0 yes (the 8-bit file, or the 4-bit file with `KEYHOLE_FIXED8`); in IQ4_NL refused: ggml's IQ4_NL search would repack whole blocks |
| F32, two dimensions | `ffn_gate_inp` (the router), `ssm_conv1d` | yes, without rounding (a router merged is no longer all bf16 values, so it loads in f32) |
| F16 | `ple_conv1d` | yes, to the nearest f16 |
| BF16 | `indexer.q_proj`, `indexer.k_proj` | yes, to the nearest bf16 |
| Q4_0 | `per_layer_token_embd` | refused: the CPU's table |
| F32, one dimension | the norms, `ssm_a`, `ssm_dt.bias`, `ffn_gate_inp_shexp` | refused by their shape |

Refused too, each with one line before the load: a file that is not a GGUF, or not a LoRA adapter (`general.type`
and `adapter.type`); an adapter for another architecture; a tensor of the file that is not half of a pair, or half
of a pair alone; a pair for a tensor the model does not have, or for a routed expert's; A and B that do not fit the
tensor; A or B in a packing other than F32, F16 or BF16; a tensor that `KEYHOLE_IQ4` reads from its copies; and any
adapter with gpt-oss. llama.cpp skips an adapter's `_norm.weight` vectors; the engine refuses them, so that what it
does not merge is never left out unsaid. After the load it checks that every pair was merged.

With `KEYHOLE_FIXED8`, a tensor both name is the side file's, with the adapter merged into it (`cargo test`'s
`lora_merges_into_the_side_files_tensor`). The adapter of this record names none of the side file's tensors.

What the real adapter exercises is the Q8_0 merge alone: the F32, F16 and BF16 ones, ranks above 1 and an alpha
other than the rank are in `cargo test` only (`lora_merges_as_llama_cpp_applies_an_adapter`: rank 2, alpha 4, a Q8_0
and an F32 tensor; `lora_rounds_as_ggml_does`).

## The two halves of one tensor

llama.cpp's converter writes two matmuls on one input as one tensor, [a | b], a's rows and then b's
(`conversion/qwen4exp.py`, `_SHARED_INPUT_MERGES`): `attn_qkv_gate` from `attn_qkv` and `attn_gate`, `ssm_beta_alpha`
from `ssm_beta` and `ssm_alpha`, `hc_attn_down_inject` and `hc_ffn_down_inject` from their `down` and `inject`. An
adapter is trained on the two and names them apart, and llama.cpp b12675 looks an adapter's name up among the model's
tensors as it stands (`src/llama-adapter.cpp`: "does not exist in base model"), so such an adapter fits no file that
holds the one tensor. The engine merges each pair into its half's rows: the first half from row 0, the second up to
the last row. Two halves must have the tensor's rows between them, and a "half" as long as the tensor is refused. In
this model's file the first 10,240 rows of `attn_qkv_gate` are q, k and v and the last 6,144 the gate, as the engine
and the lab read them (`lab/qwen4.py`, `linear_attention`).

One adapter of rank 32 and alpha 32 with 300 pairs (qkv and gate apart in the 36 linear-attention layers, `ssm_out`,
the 12 attention layers' q, k, v and output, and the shared expert's three in all 48) was refused before ("names
blk.0.attn_gate.weight, which this model does not have") and loads now: "264 tensors merged ...: rank 32, scale 1
(alpha 32), in 1.9 s", the model loaded in 20.3 s, the code prompt read at 145.51 tok/s and 40 tokens written at 45.86
(`KEYHOLE_LORA=ADAPTER $E run $MFLASH $WARMQ engine/fixtures/qwen-code-prompt.bin --tokens 40 --ctx 32768 --batch 1024
--ram-gb 24 --no-wait 0`).

The merge of that adapter had taken 131.5 s of a load of 151.5, a weight at a time on one core. It runs on every core
now, a row's sums as `rank` passes over its weights: the same f32 steps for each weight, so the same bytes. The same 40
tokens were written before and after, the gate's hash below is `e9f28ab299af01f7` as before, and the unit tests hold
their bytes (`cargo test lora`: 5, one of them the halves; 149 in all).

Not tested: this adapter's output against a reference (the lab's merge, `lab/qlora.py`, does not know the halves, and
llama.cpp refuses the adapter on this file); the three other pairs of halves on a real adapter; what the adapter does
to the model's answers. One run each. No control was run.

## The gate

The lab's merge (`lab/qlora.py`, numpy, by the same rule, Q8_0 only) writes the merged tensors alone in
`KEYHOLE_FIXED8`'s format; `lab/qwen4.py --fixed8` reads them in place of the model's, and gives the gate's reference
with the adapter in. One rig job each:

```
$PYCPU -I lab/qlora.py $A $MFLASH $L/merged.gguf
# .../merged.gguf: 96 tensors merged (alpha 1), 885,719,040 bytes of weights; SHA-256 40a207e46b28e131158600e6d067bac9f38ce44e88baed0e15bac48f135ce687
#   of their 833,617,920 weights' codes 467,157,397 changed (56.04%); of their 26,050,560 blocks' scales 22,941,912 (88.07%)
#   the change in the weights, as a share of their energy: 1.239e-03
$PYCPU -I lab/qwen4.py run $MFLASH engine/fixtures/qwen-ref-prose-tokens.json $L/prose-lora 110 --fixed8 $L/merged.gguf   # 47 s
$PYCPU -I lab/qwen4.py model-check $L/prose-lora $L/model-check-lora.bin
```

A rank-1 change moves more than half of the codes by a step: it changes 88% of the blocks' largest weight, and with
it their scale.

```
$E verify $MFLASH $W $C/model-check-qwen.bin --vram-gb 9 --still                                      # unset
KEYHOLE_LORA=$A $E verify $MFLASH $W $L/model-check-lora.bin --vram-gb 9 --still [--batch 46]
KEYHOLE_FIXED8=$L/merged.gguf $E verify $MFLASH $W $L/model-check-lora.bin --vram-gb 9 --still      # the lab's bytes
KEYHOLE_LORA=$A $E verify $MQ8 $W $C/q8-file/model-check-q8.bin --vram-gb 9 --still
KEYHOLE_FIXED8=$L/merged.gguf $E verify $MQ8 $W $C/q8-file/model-check-q8.bin --vram-gb 9 --still
KEYHOLE_FIXED8=$F8 KEYHOLE_LORA=$A $E verify $MFLASH $W $C/qwen-fixed8/model-check-fixed8.bin --vram-gb 9 --still
KEYHOLE_FIXED8=$L/fixed8-and-merged.gguf $E verify $MFLASH $W $C/qwen-fixed8/model-check-fixed8.bin --vram-gb 9 --still   # F8's 100 tensors and the 96 merged in one file
```

| the run | the load | against its check file | hash |
|---|---|---|---|
| the 4-bit file, unset | 3,255 experts in VRAM | all 2,208 picks; KL 1.3e-9; 46 of 46 | `f6619eb5c28cdb77` (of record) |
| **the adapter**, a token at a time | `KEYHOLE_LORA: 96 tensors merged from ...: rank 1, scale 1 (alpha 1), in 2.1 s`; 3,255 experts in VRAM | **all 2,208 picks; KL 3.7e-9; 46 of 46** (the lab's reference with the adapter) | **`e9f28ab299af01f7`** |
| the adapter, one batch of 46 | the same | the same | `e9f28ab299af01f7` |
| the lab's merged bytes by `KEYHOLE_FIXED8` | `KEYHOLE_FIXED8: 96 tensors from .../merged.gguf`; 3,255 | the same | `e9f28ab299af01f7` |
| the 8-bit file, the adapter | 96 merged, 2.1 s; 1,723 experts in VRAM | 872 of 2,208 picks differ, KL 9.4e-4 (its reference is without the adapter) | `64126888008857da` |
| the 8-bit file, the lab's merged bytes | 1,723 | the same | `64126888008857da` |
| `KEYHOLE_FIXED8` and the adapter | `KEYHOLE_FIXED8: 100 tensors from ...`, then 96 merged; 3,255 | 846 of 2,208 picks differ, KL 8.7e-4 (its reference is `KEYHOLE_FIXED8`'s, without the adapter) | `300f589e406c9770` |
| one side file of both | `KEYHOLE_FIXED8: 196 tensors from ...`; 3,255 | the same | `300f589e406c9770` |

- **The engine's merge is the lab's to the bit**: the same hash of every position's logits and last hidden state
  from the merge and from the lab's bytes, on both files and beside `KEYHOLE_FIXED8`. The lab computes the merge
  with numpy and ggml's rule; the engine with its own code (`lora.rs`).
- **The merge is the model the reference computes**: the lab's 32-bit pass with the lab's merged tensors picks what
  the engine picks, KL 3.7e-9, the size of every gate's (1.3e-9 unset, -3.3e-9 for `KEYHOLE_FIXED8`'s mix).
- The 8-bit file's tensors that the adapter names are the 4-bit file's bytes: the lab's merge of the 4-bit file's
  gives the 8-bit file's hash.
- On the gate's 46 tokens of prose the adapter moves 846 to 872 of 2,208 picks and the next token's KL by 8.7e-4 to
  9.4e-4, at 46 of 46 top tokens: short prompts flatter a change (`results/qwen-lossy.md`); the 250-token replies
  below say its size.

At the load, a file that is not an adapter and an engine of the other model family stop with one line:

```
KEYHOLE_LORA=$MFLASH $E verify $MFLASH $W $L/model-check-lora.bin --vram-gb 9 --still
# Error: Custom { kind: Other, error: "KEYHOLE_LORA: .../Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf: not a LoRA adapter (general.type \"model\", adapter.type \"\")" }
KEYHOLE_LORA=$A $E verify $M20 $C/wiki-20b.bin $C/model-check-20b-160.bin --ram-gb 1
# Error: Custom { kind: Other, error: "KEYHOLE_LORA: an adapter is merged into Qwen3.8-Flash-Next only, and this is gpt-oss" }
```

## How far it moves the output, beside the card

The two kept replies of `docs/modes.md` (250 tokens each, written by the 4-bit file in exact mode: code after the
1,354-token code prompt, prose after the 46-token one), followed in exact mode with the adapter (one rig job for
both), and a run without it as the floor (in the speed job below):

```
KEYHOLE_LORA=$A $E run $MFLASH $WARMQ $C/qwen-engine/code.bin --ctx 32768 --ram-gb 24 --follow $C/qwen-engine/lead-exact-code-250.bin --save $L/exact-code-lora.bin
KEYHOLE_LORA=$A $E run $MFLASH $WARMQ $C/qwen-ref/prose-tokens.bin --ctx 32768 --ram-gb 24 --follow $C/qwen-engine/lead-exact-prose-250.bin --save $L/exact-prose-lora.bin
$E run $MFLASH $WARMQ $C/qwen-engine/code.bin --ctx 32768 --ram-gb 24 --follow $C/qwen-engine/lead-exact-code-250.bin
$PYCPU -I lab/qmixed.py compare $C/qwen-engine/lead-exact-code-250.bin $L/exact-code-lora.bin     # and the same for prose
```

| against the model without the adapter, exact | the same most likely token | KL(without ‖ with) | KL(with ‖ without) |
|---|---|---|---|
| the code reply, with the adapter | 240 of 249 (96.4%) | 2.70e-2 | 2.59e-2 |
| the prose reply, with the adapter | 238 of 249 (95.6%) | 1.09e-2 | 1.21e-2 |
| the code reply, without it (the floor) | 249 of 249 | 6.3e-12 | |
| the card: WikiText-2, llama-perplexity on a Q5_K_XL file | 93.7% | 0.040 (KLD) | |

- **The same order of size as the card's**, on other texts and another file of the model: the merge is neither
  nothing (that gives the floor) nor of another scale. A distance cannot tell a sign: that the change is added, as
  llama.cpp adds B·(A·x), is in the source the merge follows; its orientation is fixed by the shapes (none of these
  tensors is square) and checked by `cargo test`'s bytes made by hand (a pair that changes one column). Of the
  positions that differ, the model without the adapter led its second choice by more than 0.3 nats at 6 of 9
  (code) and 3 of 11 (prose).
- The card's texts are WikiText-2's; these are the model's own replies, which it predicts with more confidence.

## What it costs

The short code reply, never waiting (the default mode's flags), without and with the adapter, then the floor above,
one rig job:

```
KEYHOLE_TIMES=1 [KEYHOLE_LORA=$A] $E run $MFLASH $WARMQ $C/qwen-engine/code.bin --ctx 32768 --ram-gb 24 --tokens 100 --no-wait 0
```

| never waiting, 100 tokens written | without | with the adapter |
|---|---|---|
| the load | 22.9 s; 3,412 experts in VRAM | 25.9 s (the merge 2.1 s of it); 3,410 |
| written | 42.63 tok/s | 42.38 tok/s |
| the GPU's clock: the layers up to their picks; a token in all | 10.00; 22.45 ms | 10.01; 22.60 ms |
| the prompt, 1,354 tokens | 9.7 s (139.2 tok/s) | 10.9 s (124.5 tok/s) |

- **The same within a pair's noise**: the part of a token that does not vary between runs, the GPU's work up to the
  picks, is the same to 0.01 ms, as it must be: the same packings, sizes and kernels. The 0.25 tok/s written is
  under the 0.5 that runs of the same thing differ by (`results/README.md`).
- The prompt read 1.2 s slower with the adapter; the run without it right after read it in 11.0 s (122.8 tok/s), so
  that is the spread of the read itself, not the adapter's.
- The merge is 2.1 s of one thread at every load (96 tensors, 834 million weights). The loads themselves varied
  more: 22.0 to 26.2 s with it in these jobs, 22.3 to 24.7 without, 19.2 and 20.2 with the lab's bytes as a side
  file.
- VRAM: the same bytes a tensor (3,412 and 3,410 experts at the load). Only a merged F32 router would take more: it
  then loads in f32 where the file's router is bf16 values (not measured).

## Not tested

- The F32, F16 and BF16 merges, ranks above 1 and an alpha other than the rank on the real model: only in
  `cargo test`, on small adapters made there.
- The drafting head with the adapter (`qwen-exact`): not run. The head's own file is not merged, so its drafts are
  of the model without the adapter, and the model checks each.
- Never waiting's distance with the adapter; a session of Claude Code or of the chat window with it; pictures with
  it. `servecheck` reads the model's header only, so its 27 of 27 says nothing of the weights.
- What the adapter does to the model's answers: no task was run, and no prompt was written to probe its behaviour.
- No control was run.
