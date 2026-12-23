# NemoChonk-Nano: the exact CPU path against llama.cpp, on small models of its shape

Run 2026-12-23 on a cloud VM (Intel Xeon with AVX-512 and AVX2, 4 cores, no GPU; Ubuntu 24.04), not on the reference
PC: no file of the real model was read, and no speed of it is recorded. What it holds: the engine's exact path
(`engine/src/nemochonk.rs`) computes a model of NemoChonk-Nano's architecture as llama.cpp's CPU backend does (its GDP
recurrence, three streams, sparse indexer with llama.cpp's choice among ties, latent MoE of MXFP4 experts), its batch
gives a step's bits, and its three CPU paths give the same bits. The model's own page is
[docs/nemochonk-nano.md](../docs/nemochonk-nano.md).

## What was run

- llama.cpp: ggml-org `5c9cd370bbf6` (2026-12-22, PR #35028 merged), built for the CPU as in
  [glm47-flash.md](glm47-flash.md), with the same `lab/llama_logits.cpp` (flash attention off, the caches in f32 unless
  `KV16=1`; the indexer's key cache follows the K cache's type).
- The models: `python -I lab/nemochonk_tiny.py $L OUT.gguf ...` writes a random model of llama.cpp's nemochonk
  architecture with what its loader requires of the real one (a GDP state of 128, values of 64, 3 updates, a
  convolution of 4, 3 streams, a shared expert, sigmoid routing, one KV head), width 256, 2 GDP heads, 4 attention heads
  of 64, an indexer of 2 heads of 32 keeping the top 4, 16 experts of 128 in a latent of 128, 4 a token, a vocabulary of
  512, and the stream weights as the converter stores them. `t1` (`--seed 1`, blocks `M,M-,ME,*E,ME,*E`: every kind of
  block, the experts MXFP4); `t32` (the same with `--exp-type f32`, the experts in F32, to tell MXFP4's rounding in
  llama.cpp from the graph); `big` (below).
- The tokens: 300 drawn with numpy's `default_rng(5).integers(0, 512, 300)`.
- `E` is `engine/target/release/keyhole-engine`, `W` the folder of the files.

## The graph: llama.cpp against the lab and the engine, experts in F32

```
$E nemo run $W/t32.gguf $W/tok300.bin $W/e32.bin
the indexer's choices with a tie at the edge (ggml's heap order decides): 178
300 positions in batches of 300: hash 2d3825c7bec017ea

$E glm compare $W/r32.bin $W/e32.bin 512           (llama.cpp, all 300 in one batch)
300 positions; largest |difference| 3.874e-6; mean KL(A||B) 2.348e-13, largest 5.678e-13; the same most likely token at 300 of 300
$E glm compare $W/r32-b1.bin $W/e32.bin 512        (llama.cpp, one position at a time)
300 positions; largest |difference| 4.590e-6; mean KL(A||B) 2.914e-13, largest 8.794e-13; the same most likely token at 300 of 300
$E glm compare $W/r32.bin $W/r32-b1.bin 512        (llama.cpp's batch against its own steps)
300 positions; largest |difference| 4.217e-6; mean KL(A||B) 2.730e-13, largest 7.545e-13; the same most likely token at 300 of 300
$E glm compare $W/l32.bin $W/e32.bin 512           (python -I lab/nemochonk.py run, the lab's 32-bit reference)
300 positions; largest |difference| 4.768e-6; mean KL(A||B) 3.634e-13, largest 9.664e-13; the same most likely token at 300 of 300
$E glm compare $W/r32-kv16.bin $W/e32.bin 512      (llama.cpp with its caches in f16, KV16=1)
300 positions; largest |difference| 6.141e-1; mean KL(A||B) 5.495e-5, largest 1.599e-2; the same most likely token at 300 of 300
```

The engine is as far from llama.cpp as llama.cpp's batch is from its own steps. The indexer chose at 592 of the
model's position-and-block pairs (2 attention blocks; positions 4 to 299, where more than 4 are seen), and at 178 of
them the edge was an exact tie, decided by ggml's heap order (`top_k_set`); a tie decided otherwise is not small (the
lab with a stable sort of positions in its place put position 7 of the model `M,*` off by 1.6 while every other
position held at 1e-6). llama.cpp's f16 caches move its logits by up to 0.61 on this model; the comparisons above keep
them in f32.

How the graph was found to be llama.cpp's, one kind of block at a time (`--pattern`, 60 positions, the lab against
llama.cpp): `M-,*` 1.7e-6 from the first try; `M,*`, `ME,*` and `M,*E` apart at the positions where the indexer's
choice had a tie until `top_k_set` copied ggml's heap; `ME,*` and `M,*E` with MXFP4 experts apart everywhere by 1e-2
until the experts' inputs were rounded to Q8_0 as llama.cpp's CPU rounds them (below), then 2.1e-6.

## MXFP4 experts: llama.cpp's rounding of the inputs

```
$E nemo run $W/t1.gguf $W/tok300.bin $W/e1.bin --picks $W/e1.picks --kept $W/e1.kept
picks: 300 positions x 4 MoE blocks; 0 with the last pick and the first left out within 1e-6
the indexer's choices with a tie at the edge (ggml's heap order decides): 129
300 positions in batches of 300: hash 1dfcf0d8d2b896ec
... --batch 7, --batch 1, KEYHOLE_SIMD=avx2, KEYHOLE_SIMD=scalar: hash 1dfcf0d8d2b896ec each

$E glm compare $W/lab300.bin $W/e1.bin 512          (the lab's 32-bit reference)
300 positions; largest |difference| 5.603e-6; mean KL(A||B) 3.243e-13, largest 1.163e-12; the same most likely token at 300 of 300
$E glm picks $W/lab300.picks $W/e1.picks 4 4
1200 of 1200 layer picks the same (300 positions of 4 layers)
cmp $W/lab300.sparse $W/e1.kept                      (every attention block's kept positions of every position)
(no output: the same bytes)

$E glm compare $W/ref300.bin $W/e1.bin 512          (llama.cpp)
300 positions; largest |difference| 1.624e0; mean KL(A||B) 5.243e-3, largest 1.510e-1; the same most likely token at 276 of 300
$E glm compare $W/ref300.bin $W/lab300-like.bin 512 (llama.cpp; the lab with --like-llama-cpu)
300 positions; largest |difference| 2.111e-2; mean KL(A||B) 1.788e-7, largest 1.977e-5; the same most likely token at 299 of 300
  position 186: A 213 (margin 3.815e-6), B 497 (margin 1.250e-3)
$E glm compare $W/ref300.bin $W/ref300-b1.bin 512   (llama.cpp's batch against its own steps)
300 positions; largest |difference| 1.208e-2; mean KL(A||B) 4.849e-8, largest 8.705e-6; the same most likely token at 299 of 300
  position 186: A 213 (margin 3.815e-6), B 497 (margin 1.216e-5)
```

llama.cpp's CPU rounds an expert's input to Q8_0 before its product with an MXFP4 matrix (ggml-cpu
`vec_dot_mxfp4_q8_0`), so on MXFP4 experts its logits are not 32-bit ones: a KL of 5.2e-3 from the exact path. The lab
with that rounding copied is llama.cpp's to 1.8e-7, and llama.cpp's own batch and steps are 4.8e-8 apart by the same
rounding's flips (position 186, a margin of 4e-6 on llama.cpp's side). The real file's gate is the lab's 32-bit
reference.

## The real block widths

`python -I lab/nemochonk_tiny.py $L big.gguf --pattern M-,ME,*E,M --width 3072 --gdp-heads 24 --heads 16 --head-dim 256
--idx-heads 4 --idx-dim 128 --top-k 64 --experts 32 --used 10 --latent 768 --ff 3072 --ff-exp 4096 --vocab 1024
--exp-type f32 --seed 3` (2.8 GB: NemoChonk-Nano's widths but 32 experts, a vocabulary of 1,024 and the indexer keeping
64), 200 tokens of `default_rng(9).integers(0, 1024, 200)`:

```
time $E nemo run $W/big.gguf $W/tokbig.bin $W/ebig.bin       real 0m12.841s (llama.cpp: real 0m1.283s)
the indexer's choices with a tie at the edge (ggml's heap order decides): 7
200 positions in batches of 200: hash 04273f3a13091ecd
$E glm compare $W/rbig.bin $W/ebig.bin 1024
200 positions; largest |difference| 3.397e-6; mean KL(A||B) 2.716e-13, largest 4.231e-13; the same most likely token at 200 of 200
```

The exact path is the reference, not the fast path: 10 times llama.cpp's time on these 4 cores (the GDP recurrence
and the small products run on one thread).

## The unit tests

`KEYHOLE_NO_GPU=1 cargo test --release --offline --lib -- nemochonk glm4lite`: 22 passed (10 of nemochonk's: the
pattern cut as the converter cuts it, MXFP4's decode and its bits on every path, `top_k_set` against a second
transcription of libstdc++'s heap on 300 rows of tied scores, a batch's bits, a restored state's bits, the indexer's
kept positions, the decay's floor, the files refused).

## The verification script, dry run

`NEMO=t1.gguf NEMO_VOCAB=512 NEMO_MOE_BLOCKS=4 NEMO_USED=4 bash scripts/verify_glm47_nemochonk.sh nemochonk` ran every
step on `t1` (its prompts cut by llama.cpp's tokenizer of the small vocabulary: 71 and 4,026 tokens): the lab's
reference and the engine's picks, KL and hashes as above; llama.cpp against the lab with its rounding copied, a KL of
2.8e-7 on the prose prompt. On the real file every line of its summary is TBD.

## Drafts copied from the context

`engine/src/copydraft.rs`, on `t1` and on lab/glm_tiny.py's `tiny-f32` model of GLM-4.7-Flash's shape, a prompt of 140
tokens that repeats two of its stretches (`default_rng(12)`), 64 tokens written:

```
$E nemo write $W/t1.gguf $W/rep.bin 64 --drafts 0     64 tokens in 63 passes after the prompt's; 0 drafts, 0 kept; logits hash 408e2b19454ccc75
$E nemo write $W/t1.gguf $W/rep.bin 64 --drafts 8     64 tokens in 62 passes after the prompt's; 1 drafts, 1 kept; logits hash 408e2b19454ccc75
$E glm write $W/tiny-f32.gguf $W/rep.bin 64 --drafts 0   64 tokens in 63 passes after the prompt's; 0 drafts, 0 kept; logits hash fe802c29e20bb2cf
$E glm write $W/tiny-f32.gguf $W/rep.bin 64 --drafts 8   64 tokens in 44 passes after the prompt's; 32 drafts, 19 kept; logits hash fe802c29e20bb2cf
```

The text and every logit it was picked from are the same bits with and without drafts (one hash each); a random model
writes little that its prompt holds, so how many drafts a real text keeps is for the real files (the script's `write`
lines). `cargo test ... copydraft`: the same, on the tests' own models.
