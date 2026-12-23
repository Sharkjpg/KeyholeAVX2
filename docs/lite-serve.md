# GLM-4.7-Flash and NemoChonk-Nano: the GPU path, the tiers, the server and the drafting heads

What runs for the two models beside their exact CPU paths ([glm47-flash.md](glm47-flash.md),
[nemochonk-nano.md](nemochonk-nano.md)), on the branch `feat/nemochonk-nano`. The record of what was run is
[results/lite-gpu.md](../results/lite-gpu.md); none of it was run on the reference PC or on a real file of either model,
and no speed is claimed: `scripts/verify_glm47_nemochonk.sh` measures them there.

## The GPU path (`engine/src/litegpu.rs`)

`--gpu` (a Vulkan device; `--soft-gpu` takes a software one, for tests) puts the products of every matrix whose rows are
whole blocks of 256 weights in VRAM, in Qwen4's product kernel (`kquant_kernels::product`) with a decode a packing:
the K-quants as Qwen4 packs them, MXFP4 and Q8_0 in layouts of their own, the rest decoded to f32. The norms, the
rotations, the routers, the activations and the attention stay on the CPU, so their exp, tanh and sqrt are the CPU's.

**One order of sums.** The experts VRAM does not hold are computed on the CPU in the GPU kernel's order of sums
(`gpu_dot`): 32 partial sums of four fused multiply-adds a vec4, halved 16, 8, 4, 2, 1. On a device that fuses `fma`
(RDNA4 does; llvmpipe does not) an expert gives the same bits in VRAM, in RAM or read from the drive, so where it is
never changes the text. `--gpu-order` runs every product in that order on the CPU alone, the reference the GPU path is
held to (`litegpu` tests; the script's `gpu_path`). It is not the exact path's order (16 lanes), so the GPU path's logits
are another rounding of the same sums; on the small models they were the exact path's to a KL of about 1e-13.

**The CPU beside the GPU.** In a MoE layer the experts in VRAM are submitted first, the CPU computes those in RAM and
on the drive while the GPU runs, the activations are computed on the CPU, and the down products follow the same way
(`Products::experts`).

**NemoChonk's kernels** (`engine/src/nemochonk/kernels.rs`): GDP's recurrence (a workgroup a head, a thread a column of
the state, `dot16`'s order with fused multiply-adds), the indexer's scores, and the sparse attention over the kept
positions. GDP runs on the GPU only where the device fuses `fma`, where it gives the CPU's bits; the indexer and the
sparse attention are checked against the CPU and not used in the pass yet (the attention's exp would be the device's).
Each kernel's workgroup memory is held under 32 KB by a test.

## The tiers

`--vram GB` (default 14.5) and `--ram GB` (default 24) bound the two upper tiers. The experts are planned by how often
the router picked them (`Tiers::plan`; a tie to the lower index): the most picked in VRAM (uploaded), then RAM (read in
and locked where the system lets: `madvise(WILLNEED)` and `mlock`), the rest left on the drive and read when picked
(`MADV_RANDOM`). `engine glm|nemo run|write` print the plan. The server plans again after every request from the picks
so far and moves the experts that changed tier (it prints how many). At MXFP4, NemoChonk-Nano's 14,336 experts are
47.9 GB, so most of them are in RAM and on the drive on a PC with 16 GB of VRAM and 32 GB of RAM.

## The server (`engine lite serve`, `engine/src/liteserve.rs`)

```
engine lite serve MODEL.gguf [--host 127.0.0.1] [--port 8080] [--ctx 16384] [--drafts N] [--mtp [--mtp-file MTP.gguf]]
                             [--gpu | --soft-gpu | --gpu-order] [--vram GB] [--ram GB] [--alias NAME]
engine lite prompt MODEL.gguf REQUESTS.json      # the prompt tokens of each chat request, as JSON lines
```

`GET /health`, `GET /v1/models` and `POST /v1/chat/completions`, whole or streamed (`"stream": true`, server-sent
events). The prompt is the model's chat format as llama.cpp's server renders it (`engine/src/litechat.rs`: the shipped
`GLM-4.7-Flash.jinja` and `mistralai-NemoChonk.jinja`, part by part, the template's text with its special tokens and
the request's text without; tools, tool calls and their results, `reasoning_content`, `chat_template_kwargs`
`enable_thinking`, `reasoning_effort` and `clear_thinking`). The reply's thinking comes back as `reasoning_content` and
its tool calls as `tool_calls`; `stop` strings are honored, and in a stream the text a stop string could still begin in
waits until it cannot.

**Greedy only**: the largest logit, a tie to the lower token. `temperature`, `top_p` and the other sampling settings
are read past, not used. One request is answered at a time.

**What a request keeps of the last.** A request that begins as the last one did keeps the positions they share: GLM's
cache is cut back to them; NemoChonk's recurrent state cannot be cut, so the server keeps the state where the last
prompt ended and takes it back when the new prompt begins with that prompt. A reply is the same with or without what
was kept (`lab/liteserve_check.py`).

## The drafts

`--drafts N` (default 8) copies drafts from the context (`engine/src/copydraft.rs`); `--mtp` takes them from the model's
own drafting block instead (default 3 a pass): GLM-4.7-Flash's MTP layer in its file (llama.cpp's `graph_mtp`), and
NemoChonk-Nano's in its file or in the converter's `--mtp` export (`--mtp-file`, the `mtp-...-Q8_0.gguf` beside the
model). The block reads the model's final normed state of the position before and the token, each normed, joined and
projected, runs its layer on a cache of its own, and its normed state stands for the model's in the next draft. Both
kinds of draft are checked by the model: a draft is kept while it is the token the model picks there, and a batch gives
each position the bits of a single step, so **the text and every logit are the same bits with drafts, of either kind,
as without**. `--mtp` is off by default.

## What is not done

- **MLA's attention on the GPU** (GLM): the kernel is written and checked (`glm4lite/kernels.rs`) but the pass computes
  attention on the CPU.
- **The indexer and the sparse attention in NemoChonk's pass**: checked kernels, not used (their exp is the device's).
- **Sampling**: greedy only.
- **Pictures**: neither model's vision part is read.
- **Speed**: not measured on the reference PC; the script's summary lines are TBD until it is.
