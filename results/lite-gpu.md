# GLM-4.7-Flash and NemoChonk-Nano: the GPU path, the tiers, the tekken tokenizer, the chat formats, the server, the drafting heads

The record of the code [docs/lite-serve.md](../docs/lite-serve.md) describes, run on 2026-12-23 on Claude Duet's cloud VM
(4 cores, no GPU: Vulkan's software device llvmpipe, LLVM 20.1.2, which does **not** fuse `fma`), against llama.cpp
ggml-org `5c9cd37` built for the CPU. No real file of either model was read and nothing here is a speed: the small
models are random, and every number of the real models is TBD in `scripts/verify_glm47_nemochonk.sh` on the reference
PC (RX 9070 XT, Ryzen 9 5900X).

## What holds today

All of it; nothing here was overtaken.

## The GPU path

`cargo test --release --lib -- litegpu nemochonk::kernels --nocapture` (without `KEYHOLE_NO_GPU`):

| Product, 900 outputs | the same bits as `gpu_dot` | largest difference (of the largest output) |
|---|---|---|
| F32 | 237 | 9.537e-6 (of 7.996e1) |
| Q8_0 | 256 | 1.144e-5 (of 9.261e1) |
| MXFP4 | 316 | 1.526e-5 (of 1.348e2) |
| Q4_K | 257 | 3.815e-6 (of 2.833e1) |

llvmpipe rounds each multiply and add apart, so these are not the bits; on a device that fuses `fma` the test asks for
every output's bits (`fma fused: false` here). The same holds for NemoChonk's kernels: GDP's recurrence, 211 of 640
outputs the same bits, the largest difference 3.725e-9; the indexer's scores, 652 of 1,821, 1.144e-5; the sparse
attention, the largest difference 5.215e-8.

On the small models (`engine glm|nemo run`, 300 positions, `engine glm compare`):

| | largest difference | mean KL | the same most likely token |
|---|---|---|---|
| NemoChonk (MXFP4 experts): exact path against `--gpu-order` | 4.023e-6 | 3.151e-13 | 300 of 300 |
| NemoChonk: `--gpu-order` against `--soft-gpu` | 4.411e-6 | 2.819e-13 | 300 of 300 |
| GLM (F32): exact path against `--soft-gpu` | 2.861e-6 | 1.276e-13 | 300 of 300 |

The exact path's hashes stayed what they were before the GPU's code (NemoChonk `1dfcf0d8d2b896ec` and `2d3825c7bec017ea`,
GLM `48be2ad064c69080`).

## The tiers

The GPU tests place GLM's 16 small experts in VRAM at a budget of 1 GiB (25,116,672 bytes used) and none at 0, and
NemoChonk's 48 at 1 GiB and none at 1 byte. The server on the small GLM chat model with `--soft-gpu --vram 0.02` planned
9 experts in VRAM and 7 in RAM, moved 8 between tiers after its first request, and its replies were the same as a fresh
server's (`lab/liteserve_check.py`; on llvmpipe the two orders are not the same bits, so this is the greedy text, not
the logits).

## The tekken tokenizer

`lab/llama_tekken.cpp` against llama.cpp's `llama_vocab_regex_split` (`python -I lab/tekken.py pieces`): both splits,
`tekken` and `tekken-num3`, cut 171 of 171 texts as llama.cpp's (`engine/fixtures/tekken-pieces.json`; 102 of them cut
otherwise by the two). A tekken vocabulary of 1,478 tokens and 1,200 merges learned from those texts (`lab/tekken.py
vocab`) gave llama-tokenize's tokens for 171 of 171 texts with either split (`engine tokcheck`; 47,109 and 46,364 tokens),
and 174 of 174 in the script's `lite` step, whose texts include the repository's newer files.

## The chat formats

`lab/llama_chat.cpp` (llama.cpp's `common_chat_templates_apply`, as its server renders a request) against
`engine/src/litechat.rs` on the 22 requests of `engine/fixtures/lite-chat.json` (system prompts, turns of one role in a
row, thinking given and stripped, tool definitions, tool calls with string, number, object and null arguments, results
in and out of their calls' order, `enable_thinking` false, `reasoning_effort` low and max): every request's parts
(template text or the request's own) are llama.cpp's for both templates. With a vocabulary (the small chat models of
`lab/glm_tiny.py --chat` and `lab/nemochonk_tiny.py --chat`), `engine lite prompt` gave the tokens llama.cpp's server
code makes for 22 of 22 requests with each model (4,623 and 3,633 tokens; NemoChonk's BOS as the vocabulary adds it).

## The server

`python -I lab/liteserve_check.py ENGINE MODEL` on the small chat models: a conversation of four requests (each but the
first keeping 63 to 156 positions of the one before), two of them streamed, with no drafts and with 8 a pass, with
`--mtp`, and with `--soft-gpu`: every reply's text, thinking, tool calls and finish the same as a fresh server's answer
to that request alone with no drafts.

## The drafting heads

`cargo test -- drafting_block`: for both models, the block's cache after passes cut back (GLM's `back`) or taken back
(NemoChonk's `restore` and the kept tokens again) is the bits of the same tokens run as one batch, its drafts the same,
and 24 tokens written with its drafts are the same tokens and the same logits' bits as without. `engine glm|nemo write
--mtp` on the small models gave the same logits' hash as `--drafts 0` (GLM `3b57ff8b4191b6dc`, NemoChonk
`5c584213bf0fe228`). The small models' blocks are random, so their drafts were kept 0 times: how many a trained block's
are kept is the reference PC's to measure.

## The test suite

`KEYHOLE_NO_GPU=1 cargo test --release --offline --no-fail-fast`: 382 of 383 of the library's tests pass, one is
ignored, and the binaries' 8 pass. The one that fails, `store::tests::linux::a_lock_past_the_limit_fails`, fails the same
on upstream main in this VM, whose user is root. The tests of Qwen4 and
Flash-Next are among the 382.

## Repeating it

```
L=llama.cpp at 5c9cd37, built for the CPU with the targets llama, llama-common and llama-tokenize
g++ -O1 -std=c++17 -I$L/src -I$L/include -I$L/ggml/include lab/llama_tekken.cpp -L$L/build/bin -lllama -Wl,-rpath,$L/build/bin -o llama_tekken
g++ -O1 -std=c++17 -I$L/common -I$L/src -I$L/include -I$L/ggml/include -I$L/vendor lab/llama_chat.cpp -L$L/build/bin -lllama-common -lllama -lggml -lggml-base -Wl,-rpath,$L/build/bin -o llama_chat
bash scripts/verify_glm47_nemochonk.sh lite     # with LLAMA_DIR=$L and the two programs in $OUT
```
