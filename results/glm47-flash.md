# GLM-4.7-Flash: the exact CPU path against llama.cpp, on small models of its shape

Run 2026-12-23 on a cloud VM (Intel Xeon with AVX-512 and AVX2, 4 cores, no GPU; Ubuntu 24.04), not on the reference
PC: no file of the real model was read (its smallest useful file is 17.5 GB), and no speed is recorded. What it holds:
the engine's exact path (`engine/src/glm4lite.rs`) computes a model of GLM-4.7-Flash's architecture as llama.cpp's
CPU backend does, its batch gives a step's bits, its three CPU paths give the same bits, and its two GPU kernels give
the CPU's numbers on a software Vulkan device. The model's own page is [docs/glm47-flash.md](../docs/glm47-flash.md).

## What was run

- llama.cpp: ggml-org `5c9cd370bbf6` (2026-12-22), built for the CPU (`cmake -B build -DCMAKE_BUILD_TYPE=Release
  -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF; cmake --build build --target
  llama`), and two small programs of the lab against it:
  `g++ -O2 -std=c++17 lab/llama_logits.cpp -I$L/include -I$L/ggml/include -L$L/build/bin -lllama -lggml -lggml-base
  -Wl,-rpath,$L/build/bin -o llama_logits` (every position's logits, flash attention off, the KV cache in f32 unless
  `KV16=1`), and `g++ -O1 -std=c++17 -I$L/src -I$L/include lab/llama_split.cpp $L/src/unicode.cpp
  $L/src/unicode-data.cpp -o llama_split` (llama.cpp's llama3 split).
- The models: `python -I lab/glm_tiny.py $L OUT.gguf ...` writes a random model of llama.cpp's deepseek2 architecture
  with GLM-4.7-Flash's head sizes (`kv_lora_rank` 512, keys of 192 + 64, values of 256), one dense layer and two of 8
  experts, 4 a token, a shared expert, a sigmoid router with a bias, `expert_weights_scale` 1.8, width 256, 2 heads, a
  vocabulary of 512. `tiny-f32` (`--seed 1`), `tiny-q8` (`--type q8_0 --seed 2 --kb32`: the matrices in Q8_0 but
  `attn_k_b` and `attn_v_b` in F32, below), `tiny-q8-mtp` (the same with a drafting head's layer, `--nextn 1`).
- The tokens: 300 drawn with Python's `random.seed(4)`, `random.randrange(512)`.
- `E` is `engine/target/release/keyhole-engine`, `W` the folder of the files.

## The model, llama.cpp against the engine and the lab

```
$E glm run $W/tiny-f32.gguf $W/toks300.bin $W/eng-tiny-f32.bin --picks $W/picks-tiny-f32.bin
picks: 300 positions x 2 layers; 0 picks with the fourth and fifth within 1e-6 of each other
300 positions in batches of 300: hash 7e5f77965e4216b0
$E glm run $W/tiny-f32.gguf $W/toks300.bin $W/eng-tiny-f32-b7.bin --batch 7
300 positions in batches of 7: hash 7e5f77965e4216b0
KEYHOLE_SIMD=avx2 $E glm run ...        hash 7e5f77965e4216b0
KEYHOLE_SIMD=scalar $E glm run ...      hash 7e5f77965e4216b0

$E glm compare $W/llama-tiny-f32.bin $W/eng-tiny-f32.bin 512          (llama.cpp, all 300 in one batch)
300 positions; largest |difference| 2.384e-6; mean KL(A||B) 9.326e-14, largest 2.994e-13; the same most likely token at 300 of 300
$E glm compare $W/llama-tiny-f32-step.bin $W/eng-tiny-f32.bin 512     (llama.cpp, one position at a time)
300 positions; largest |difference| 2.742e-6; mean KL(A||B) 1.008e-13, largest 2.954e-13; the same most likely token at 300 of 300
$E glm compare $W/llama-tiny-f32.bin $W/llama-tiny-f32-step.bin 512   (llama.cpp's batch against its own steps)
300 positions; largest |difference| 2.205e-6; mean KL(A||B) 8.231e-14, largest 1.822e-13; the same most likely token at 300 of 300
$E glm compare $W/lab-tiny-f32.bin $W/eng-tiny-f32.bin 512            (python -I lab/glm4lite.py run ...)
300 positions; largest |difference| 3.338e-6; mean KL(A||B) 1.355e-13, largest 5.306e-13; the same most likely token at 300 of 300
$E glm picks $W/labpicks-f32.bin $W/picks-tiny-f32.bin 2 4
600 of 600 layer picks the same (300 positions of 2 layers)
```

So on F32 weights the engine is llama.cpp's to its own rounding: the engine and llama.cpp are as far apart (2.4e-6,
KL 9e-14) as llama.cpp's batch is from its own steps (2.2e-6, KL 8e-14). The 300 positions pass two chunks of the
latent's sums (256 positions a chunk). A batch of 300, of 7 and a step each (the unit test
`a_batch_gives_each_position_a_steps_bits`, F32, Q8_0 and Q4_K) give the same bits, and so do AVX-512, AVX2 and plain
Rust.

**llama.cpp's KV cache in f16** (its default) moves it: `KV16=1` gave a largest difference of 1.194e-3 and a KL of
1.6e-8 from the engine, every most likely token the same. The verification script runs llama.cpp with the cache in f32.

**On Q8_0 weights**, llama.cpp's CPU rounds the input of each product to Q8_0:

```
$E glm compare $W/lab-tiny-q8.bin $W/eng-tiny-q8.bin 512
300 positions; largest |difference| 2.980e-6; mean KL(A||B) 1.300e-13, largest 3.074e-13; the same most likely token at 300 of 300
$E glm compare $W/llama-tiny-q8.bin $W/eng-tiny-q8.bin 512
300 positions; largest |difference| 1.030e0; mean KL(A||B) 1.119e-3, largest 6.187e-2; the same most likely token at 286 of 300
$E glm compare $W/llama-tiny-q8.bin $W/lab-tiny-q8-like.bin 512       (the lab rounding as llama.cpp: --like-llama-cpu)
300 positions; largest |difference| 7.332e-1; mean KL(A||B) 2.108e-4, largest 3.113e-2; the same most likely token at 291 of 300
```

The exact path and the lab agree on the packed file as on F32 (KL 1.3e-13); llama.cpp is 1.1e-3 from both. The lab's
copy of llama.cpp's rounding (Q8_0 of the input, its scale in f16) closes four fifths of that, not all of it: what is
left was not found (llama.cpp's CPU may repack Q8_0 for AVX-512 and round otherwise; not read). The 14 positions where
llama.cpp's most likely token differs had margins of up to 0.22 on llama.cpp's side and 0.82 on the exact path's. A
random model's logits are flatter than a trained one's, so this says how llama.cpp's rounding can move a token, not how
often it will on the real model: that is the verification script's to measure.

**The drafting head's layer** in the file changes nothing of the model: `tiny-q8-mtp` gave `tiny-q8`'s hash
(`ae6a514134a851ac`), and a largest difference of 0 between their logits.

**What did not work.** llama.cpp stopped on a version of `tiny-q8` with `attn_k_b` and `attn_v_b` in Q8_0 as well, while
building its graph (`ggml-backend.cpp:1774: GGML_ASSERT(*cur_backend_id != -1) failed`, in `llama_init_from_model`):
an operation of the absorbed attention that its CPU backend takes in no buffer, with this model's two heads. Not
followed further; `--kb32` keeps the two in F32. What packing unsloth's files keep them in was not read.

## The pre-tokenizer

`python -I lab/glm4lite.py pieces llama_split engine/fixtures/glm-pieces.json`: 421 texts (10 of the lab's own, with
marks, other scripts' digits, runs past three digits and GLM's chat markers; 60 of `lab/qwenfixture.py`'s; 351 pieces of
the repository's files) cut by llama.cpp's `unicode_split_llama3`. The unit test
`tokenizer::tests::glm4_cuts_as_llama_cpps_llama3_split` cuts all 421 the same. The marks' table
(`engine/src/tokenizer/letters.rs`, `MARKS`) is Python's Unicode 15.1, at 0 code points from llama.cpp's
`unicode-data.cpp` (`python -I lab/qwenfixture.py letters $L/src/unicode-data.cpp`).

## The GPU kernels on llvmpipe

`cargo test --release --offline glm4lite::kernels -- --nocapture`, with Mesa's llvmpipe (LLVM 20.1.2) as the Vulkan
device (`apt install mesa-vulkan-drivers`; the engine itself refuses a CPU adapter, the tests take one):

```
ROUTE on llvmpipe (LLVM 20.1.2, 256 bits) (Cpu): 500 of 500 positions' picks the CPU's (0 others within 1e-6); weights within 1.192e-7
scores on llvmpipe (LLVM 20.1.2, 256 bits) (Cpu): 76 of 300 the CPU's bits; the device's fma is not fused
ATTEND on llvmpipe (LLVM 20.1.2, 256 bits) (Cpu): largest difference from the CPU 4.388e-7 of the latent's largest value (exp is the device's own)
```

and in the same test a run of 40 positions (560 to 599, three heads, past two chunks) gave each position the bits it
gave alone. llvmpipe rounds `fma` twice ((1 + 2^-12)^2 - (1 + 2^-11) came out 0, not 2^-24), so its scores cannot be
the CPU's bits; on a device that fuses, the test asks for all 300. That is the RX 9070 XT's to answer. Workgroup memory:
ATTEND 3,332 bytes, ROUTE none (naga's sizes, `the_kernels_compile_and_fit_their_workgroup_memory`).

## The tests

`KEYHOLE_NO_GPU=1 cargo test --release --offline`: 356 passed, 1 failed, 1 ignored. The one that failed,
`store::tests::linux::a_lock_past_the_limit_fails`, fails the same on the commit before these (973a7b3: 342 passed, 1
failed): the VM runs as root, so a lock past the limit succeeds. Without `KEYHOLE_NO_GPU` the engine's own GPU tests
fail here (no GPU adapter but llvmpipe, which gpu.rs refuses), and the four of `glm4lite::kernels` pass on llvmpipe.

## Not checked

The real model's files (their packings, whether they carry the drafting head, their tokenizer and chat template), any
speed, any GPU but llvmpipe, Windows. Each is a step of `scripts/verify_glm47_nemochonk.sh`.
