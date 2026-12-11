# Qwen3.8-Flash-Next: numbers

**Status:** The main notebook for the model, written in order from 2026-11-25: its control on llama.cpp, the engine's first stages, exact mode, never waiting, real sessions, the drafting head and the context's checkpoints. Each section holds the state of its own day: the head, "researched, not in the engine" in its section's title, is on by default in `qwen` since 2026-11-30 (the last point of "The head in a session"). Kernel work continues in [qwen-kernels.md](qwen-kernels.md). Numbers of the day: [now.md](now.md).

In this file: [The control](#the-control-qwen38-27b-on-llamacpp-all-in-vram) · [Stage 1](#stage-1-the-model-runs-in-our-engine-and-equals-the-labs-reference) · [Never waiting for the SSD](#never-waiting-for-the-ssd-28-to-30-toks-and-how-far-it-is-from-exact) · [Exact mode's SSD part](#exact-modes-ssd-part-what-was-gained-and-what-the-drive-will-not-give) · [Real sessions](#real-sessions-a-reply-starts-with-the-wrong-experts-in-vram) · [The head](#the-head-that-proposes-further-tokens-researched-not-in-the-engine) · [Images](#images-researched-the-encoder-is-in-the-engine-not-yet-joined) · [Checkpoints](#the-context-goes-back-checkpoints-of-the-recurrent-state)

The model to run from 2026-11-25; the engine now runs Qwen4-35B-A3B beside it
([qwen4-35b.md](qwen4-35b.md)). What the model is:
`docs/qwen4exp.md`. This file holds what was measured, and what is only computed is
marked so. Downloads: `results/models.md`.

## What holds today

What still stands from the sections below, as of 2026-12-11. The page of record for the day's numbers is [now.md](now.md) ("Qwen3.8-Flash-Next" and "The defaults"); where it, [vs-llamacpp.md](vs-llamacpp.md) or [docs/modes.md](../docs/modes.md) has a later or other number than this file, both are given.

**The model and where its experts sit.** 48 layers of 512 experts, ten picked a token beside a shared expert ([docs/qwen4exp.md](../docs/qwen4exp.md), section 3); the 4-bit file (IQ4_NL) is 102 GB, its routed experts 68 GB. A token reads 4.61 GB of fixed weights, all in VRAM, and 480 experts of 2.76 MB ([What a token reads](#what-a-token-of-the-big-model-reads-computed-from-the-files-table-of-tensors)). VRAM holds what room is left: 2,307 to 2,775 experts at the loads of 2026-12-04 with the drafting head ([Copied drafts never waiting](#copied-drafts-never-waiting-off-by-default-on-both-models-2026-12-04)). 24 GB of locked RAM hold 8,642 ([24 GB of RAM](#24-gb-of-ram-for-the-experts-instead-of-20)). The rest of the 24,576 are read from the drive when a token picks them.

**The modes** (what each promises today: [docs/modes.md](../docs/modes.md)):
- `qwen`, the default: never waiting. While the model writes, a pick whose expert is in neither VRAM nor RAM is stood in for by the best expert memory holds, with its own weight, and read behind; a layer's heaviest missing pick is still waited for; a prompt is routed exactly ([Never waiting for the SSD](#never-waiting-for-the-ssd-28-to-30-toks-and-how-far-it-is-from-exact)). A written token moves 8 experts into VRAM ([Real sessions](#real-sessions-a-reply-starts-with-the-wrong-experts-in-vram)). The drafting head, three drafts a pass, is on where its file is since 2026-11-30 ([The head](#the-head-that-proposes-further-tokens-researched-not-in-the-engine)).
- `qwen-exact`: every expert computed, a token waits for the drive, 2 moves a token, with the head. Its output is the lab's 32-bit reference's (46 tokens: all 2,208 picks, KL 1.3e-9, [Stage 1](#stage-1-the-model-runs-in-our-engine-and-equals-the-labs-reference)) until the first near tie: on 2,150 tokens none of the first 1,845 tokens' picks differed ([The indexer](#the-indexer-past-2050-positions-the-engine-attends-as-the-model-does)). Drafts copied from the context are on wherever a pass writes exactly ([Drafts copied from the context](#drafts-copied-from-the-context-a-file-written-again-at-240-toks-for-125-the-prompts-of-record-as-before-2026-12-04)).
- Measured here and in no launcher: `qwen-fast` (wait for the heaviest missing pick only at a weight of 0.16 or more), `--draft 6`, the head's list (`KEYHOLE_HEAD_LIST`), copied drafts never waiting (`KEYHOLE_LOOKUP=1`). The other words (`qwen-lean`, `qwen-fixed8`, `qwen-q8`) are measured in other records; [docs/modes.md](../docs/modes.md) lists them.

**The speeds that stand** (with the head unless said):
- The code reply (250 tokens after the 1,354-token code prompt), never waiting: 66.78 tok/s on 2026-12-04 at night in [now.md](now.md) (from [qwen-kernels.md](qwen-kernels.md)); this file's latest are 63.88, 64.29 and 62.35 the same day ([The head's drafts over a list](#the-heads-drafts-over-a-list-of-tokens-faster-on-the-code-reply-not-on-prose-or-with-the-adapter-2026-12-04), without the list), and 50.6 to 50.9 without the head (2026-11-30, [The head](#the-head-that-proposes-further-tokens-researched-not-in-the-engine)). [vs-llamacpp.md](vs-llamacpp.md) ran it later: 69.74 on 2026-12-05, 68.51 on 2026-12-08 (61.47 over 3,000 tokens).
- Exact: 22.8 to 23.5 tok/s without the head ([A token outside the drive](#a-token-outside-the-drive-the-gpus-part-short-runs-a-steps-moves), 2026-11-25, the figure [docs/modes.md](../docs/modes.md) gives); with the head 34.29 on 300 tokens, not pinned, under a download ([Deeper passes](#deeper-passes-where-the-head-is-sure-faster-on-one-reply-not-where-it-counts), 2026-12-04); in [vs-llamacpp.md](vs-llamacpp.md) 36.99 (2026-12-05), 42.92 over 250 tokens and 36.00 over 3,000 (2026-12-08).
- Claude Code sessions: 53.8 tok/s on 2026-12-04 ([now.md](now.md)); 46.9 with the head and 42.0 without on 2026-11-30, sessions of different work ([The head](#the-head-that-proposes-further-tokens-researched-not-in-the-engine)). The scripted session drawn as the server draws: 45.1 on average ([Deeper passes](#deeper-passes-where-the-head-is-sure-faster-on-one-reply-not-where-it-counts), 2026-12-04).
- Reading the code prompt: 148 to 155 tok/s here ([A long prompt](#a-long-prompt-a-quarter-faster-and-the-drive-under-it), 2026-11-26); 190.36 on release 0.1.5's engine ([qwen-read.md](qwen-read.md), 2026-12-09); 213.25 in [vs-llamacpp.md](vs-llamacpp.md) (2026-12-08).
- llama.cpp on the same file: 5.1 tok/s here (b12675); 5.28 in [vs-llamacpp.md](vs-llamacpp.md) (b12977, 2026-12-05), where Keyhole wrote 13.2 times as fast never waiting and 7.0 times exact.

**How far never waiting is from exact.** Picks stood in for: 5.7% on the code reply ([Copied drafts never waiting](#copied-drafts-never-waiting-off-by-default-on-both-models-2026-12-04)); 5.2% of a Claude Code session's without the head, 5.9 and 6.7% with it ([now.md](now.md)). On exact's kept 250 tokens, 2026-12-04: the code reply 242 of 249 positions with exact's most likely token, KL 1.47e-2; prose 237 of 249, 2.22e-2 (the same section). [now.md](now.md) gives the code reply's KL as 1.58e-2 without the head and 1.63e-2 with it; [docs/modes.md](../docs/modes.md) 240 to 244 of 249 and 1.5e-2, prose 233 and 2.7e-2 (earlier runs). Fifteen small tasks: exact's final answer in all fifteen, in 25 to 29% less time ([Tasks](#tasks-answered-by-the-big-model-a-small-check)).

**What the head and the moves gave.** The head: the code reply 60.3 to 61.3 tok/s against 50.6 to 50.9 never waiting (2026-11-30); exact, the scripted session 18.6 to 22.6 at temperature 0 and 6% drawn. The moves: 8 a token never waiting took VRAM's share of a session's written picks from 40.1% to 49.7% (25.7 to 27.3 tok/s); the copy engine 55.3 against 53.6 (2026-12-01); packing straight into VRAM 63.1 against 60.9 (2026-12-02); the checking run in halves 54.7 ms a pass against 56.9 in one piece ([A pass's checking run](#a-passs-checking-run-part-by-part-the-cpus-experts-set-its-pace-2026-12-04)).

**What limits it.**
- RAM's rate: the CPU's experts take 27.8 ms of a 53 ms pass of four, at 44.6 to 44.8 us an expert against a floor of 44.0 at 62.8 GB/s ([A pass's checking run](#a-passs-checking-run-part-by-part-the-cpus-experts-set-its-pace-2026-12-04)); RAM gives 61 to 63 GB/s however read ([now.md](now.md)).
- The moves' packing: the draft steps still wait 0.75 to 0.86 ms a pass for it ([The moves packed straight into VRAM](#the-moves-packed-straight-into-vram-about-3-more-with-the-head)).
- The drive: a layer missing n experts waits 0.23 + 0.47 n ms, 12.4 to 15.7 ms of an exact token ([Exact mode's SSD part](#exact-modes-ssd-part-what-was-gained-and-what-the-drive-will-not-give)). The file read 6.5 GB/s when new ([The experts' bytes](#the-experts-bytes-kernels-and-one-store-for-both-models)); the drive ages it: 6.3 GB/s just after it was written again, 5.1 a day or two later ([now.md](now.md)).
- In sessions a reply starts with another text's experts in VRAM; the longer the context, the fewer experts VRAM holds ([Real sessions](#real-sessions-a-reply-starts-with-the-wrong-experts-in-vram); [now.md](now.md)).

**Measured and not built or not kept.**
- Each expert in one piece in the file: one read of 2,764,800 bytes 0.77 to 0.85 ms, three of 921,600 0.70 to 0.79; not written ([Exact mode's SSD part](#exact-modes-ssd-part-what-was-gained-and-what-the-drive-will-not-give)).
- Reading ahead on the next layer's router: 20.3 tok/s for 21.6; the router's runners-up read ahead: -0.1 to +0.2 tok/s at best; guessing from the same token's last use: 2.2 of 25.6 misses caught for 11.8 reads (the same section).
- Leaving a missing expert out and rescaling the other nine: KL 5.2e-2 on the code reply for 2.3e-2 ([Never waiting for the SSD](#never-waiting-for-the-ssd-28-to-30-toks-and-how-far-it-is-from-exact)).
- `qwen-fast`: the scripted session at 35.7 and 35.4 tok/s for 29.7 and 29.3, but 3 to 5 of its 8 replies cut where the default cut 0 or 1; out of the launchers ([A written token kernel by kernel](#a-written-token-kernel-by-kernel-the-first-rewrite-in-work)).
- The copies out of VRAM on a compute queue: 52.7 and 52.6 tok/s for 54.1 and 55.8 ([The moves on the copy engine](#the-moves-on-the-copy-engine-about-3-with-the-head)); packing with streaming stores: 3.94 ms for 3.43 ([The moves packed straight into VRAM](#the-moves-packed-straight-into-vram-about-3-more-with-the-head)).
- `--draft 6`: the code reply 67.4 tok/s for 64.3, but 2% slower with the Swift adapter and the session 44.5 and 41.2 for 45.1; a gate on the measured price, taken out: sessions 44.8, 43.4 and 45.7 ([Deeper passes](#deeper-passes-where-the-head-is-sure-faster-on-one-reply-not-where-it-counts)).
- The mask before B's experts: the layers 41.51 ms a pass for 42.07, inside the runs' spread; B computing A's experts first: 18.07 ms for 17.78 ([A pass's checking run](#a-passs-checking-run-part-by-part-the-cpus-experts-set-its-pace-2026-12-04)).
- The head's list, off unless set: the code reply 66.26 to 67.16 tok/s for 62.35 to 64.29, but prose keeps fewer drafts (2.64 to 2.74 a pass) ([The head's drafts over a list](#the-heads-drafts-over-a-list-of-tokens-faster-on-the-code-reply-not-on-prose-or-with-the-adapter-2026-12-04)).
- Copied drafts never waiting, off: the code reply 59.60 tok/s for 60.16 and KL 2.04e-2 for 1.47e-2; the session 39.9 and 41.8 for 42.8 and 44.3 ([Copied drafts never waiting](#copied-drafts-never-waiting-off-by-default-on-both-models-2026-12-04)).

**Overtaken.** Exact's 17.3 tok/s ([Stages 2 and 3](#stages-2-and-3-experts-in-the-tiers-exact-17-to-18-toks)), 19.8 ([Prompts in batches](#prompts-in-batches-exact-100-toks-and-why-replies-gained-little)), 21.1 ([24 GB of RAM](#24-gb-of-ram-for-the-experts-instead-of-20)) and 21.5 ([Exact mode's SSD part](#exact-modes-ssd-part-what-was-gained-and-what-the-drive-will-not-give)) by 22.8 to 23.5 ([A token outside the drive](#a-token-outside-the-drive-the-gpus-part-short-runs-a-steps-moves)). Never waiting's 28 to 30 ([Never waiting for the SSD](#never-waiting-for-the-ssd-28-to-30-toks-and-how-far-it-is-from-exact)), 31.7 and 34.0 (the sections after it), and 37.7 to 38.9 in [A written token kernel by kernel](#a-written-token-kernel-by-kernel-the-first-rewrite-in-work), by the head's sections from 2026-11-30 on. Prompt reading's 103.3 ([Prompts in batches](#prompts-in-batches-exact-100-toks-and-why-replies-gained-little)) by 148 to 155 ([A long prompt](#a-long-prompt-a-quarter-faster-and-the-drive-under-it)) and 190.36 on release 0.1.5's engine ([qwen-read.md](qwen-read.md)). llama.cpp's 5.1 by 5.28 ([vs-llamacpp.md](vs-llamacpp.md)). The head section's title and its first readings in sessions by its own last point (on by default since 2026-11-30). "A step moves nothing" never waiting, by 8 moves in the same section ([Real sessions](#real-sessions-a-reply-starts-with-the-wrong-experts-in-vram)). [Images](#images-researched-the-encoder-is-in-the-engine-not-yet-joined): "not yet joined" by [docs/qwen4-vision.md](../docs/qwen4-vision.md) (2026-11-26: the join and pictures in the server built). [The indexer](#the-indexer-past-2050-positions-the-engine-attends-as-the-model-does)'s context of 49,152 at most, by contexts up to 131,072 ([docs/modes.md](../docs/modes.md)). [Not measured yet](#not-measured-yet): tasks are answered in [Tasks](#tasks-answered-by-the-big-model-a-small-check), batches of 64 and 1,024 were held against the lab in [The indexer](#the-indexer-past-2050-positions-the-engine-attends-as-the-model-does) and [A long prompt](#a-long-prompt-a-quarter-faster-and-the-drive-under-it), and long Claude Code sessions are in [now.md](now.md).

**Not checked.** Flash-Next's speeds after 2026-12-08: [now.md](now.md)'s Flash-Next section was not checked again on 2026-12-11, and [vs-llamacpp.md](vs-llamacpp.md) ran Flash-Next for releases 0.1.3 and 0.1.4 (2026-12-08) but not for 0.1.5 or 0.1.8, whose engine printed its gate's hash `f6619eb5c28cdb77` only; exact mode's speeds predate the last kernel work ([docs/modes.md](../docs/modes.md)). The prose reply with the head since its last change, and a Claude Code session with the copy engine and the packing into VRAM. Copied drafts in `qwen-exact`, whose room of 170 experts was not weighed. Why 0.1.4's two never-waiting runs were 24% apart, and why 3,000 tokens write slower than 250 ([vs-llamacpp.md](vs-llamacpp.md)). Video and image prompts past 2,050 positions ([Images](#images-researched-the-encoder-is-in-the-engine-not-yet-joined)); going back in a Claude Code session at 27,000 tokens ([The context goes back](#the-context-goes-back-checkpoints-of-the-recurrent-state)).

## The sections, by date

| Date | Section | Result | Standing |
|---|---|---|---|
| 2026-11-25 | [The control: Qwen3.8-27B on llama.cpp](#the-control-qwen38-27b-on-llamacpp-all-in-vram) | the dense sibling at 31.8 tok/s, about 60 on code with its head | history (the 27B is archived) |
| 2026-11-25 | [The big model on llama.cpp: 5 tok/s](#the-big-model-on-llamacpp-5-toks) | 5.1 tok/s, b12675 | overtaken by [vs-llamacpp.md](vs-llamacpp.md) (5.28, b12977) |
| 2026-11-25 | [What a token of the big model reads](#what-a-token-of-the-big-model-reads-computed-from-the-files-table-of-tensors) | 5.94 GB a token, 4.61 fixed (computed) | holds; its speed forecast overtaken by the measurements |
| 2026-11-25 | [The text side](#the-text-side-tokens-in-and-out-equal-to-llamacpps) | 237 of 237 texts cut as llama.cpp cuts them | holds |
| 2026-11-25 | [Stage 1](#stage-1-the-model-runs-in-our-engine-and-equals-the-labs-reference) | all 2,208 picks the lab's, KL 1.3e-9 | holds (the gate); its 2.9 tok/s history |
| 2026-11-25 | [Stages 2 and 3](#stages-2-and-3-experts-in-the-tiers-exact-17-to-18-toks) | exact at 17.3 tok/s | overtaken by A token outside the drive |
| 2026-11-25 | [What each tier policy would serve](#what-each-tier-policy-would-serve-from-recorded-routing) | the prompt's moves: VRAM's share 28.8% to 54.2% (replay) | history (built in Prompts in batches) |
| 2026-11-25 | [What routing looks like](#what-routing-looks-like-flat-weights-half-predictable-picks) | 90% of a layer's weight needs 8.8 of the ten | holds |
| 2026-11-25 | [The experts' bytes](#the-experts-bytes-kernels-and-one-store-for-both-models) | the new file read at 6.5 GB/s | holds; the rate falls as the file ages ([now.md](now.md)) |
| 2026-11-25 | [Prompts in batches](#prompts-in-batches-exact-100-toks-and-why-replies-gained-little) | a prompt at 103.3 tok/s | overtaken by A long prompt |
| 2026-11-25 | [The indexer](#the-indexer-past-2050-positions-the-engine-attends-as-the-model-does) | 2,150 tokens: no pick differs in the first 1,845 | holds; its context cap overtaken |
| 2026-11-25 | [What never waiting would stand in for](#what-never-waiting-would-stand-in-for-from-the-long-passs-routing) | 6.6% of picks stood in for (replay) | history (measured in the next section) |
| 2026-11-25 | [Never waiting for the SSD](#never-waiting-for-the-ssd-28-to-30-toks-and-how-far-it-is-from-exact) | 29.5 tok/s, KL 2.3e-2 | the rule holds; the speed overtaken |
| 2026-11-25 | [24 GB of RAM for the experts](#24-gb-of-ram-for-the-experts-instead-of-20) | never waiting 31.7 tok/s, 4.8% stood in for | the setting holds; the speeds overtaken |
| 2026-11-25 | [Exact mode's SSD part](#exact-modes-ssd-part-what-was-gained-and-what-the-drive-will-not-give) | a layer waits 0.23 + 0.47 n ms | holds; its speeds overtaken |
| 2026-11-25 | [A token outside the drive](#a-token-outside-the-drive-the-gpus-part-short-runs-a-steps-moves) | exact 22.8 to 23.5 tok/s | holds for exact without the head; never waiting's 34.0 overtaken |
| 2026-11-26 | [A long prompt](#a-long-prompt-a-quarter-faster-and-the-drive-under-it) | a cold prompt at 148 to 155 tok/s | overtaken by [qwen-read.md](qwen-read.md) (190.36 on release 0.1.5's engine) |
| 2026-11-26 | [Real sessions](#real-sessions-a-reply-starts-with-the-wrong-experts-in-vram) | 8 moves: 49.7% of written picks in VRAM | holds |
| 2026-11-26 on | [A written token kernel by kernel](#a-written-token-kernel-by-kernel-the-first-rewrite-in-work) | the scripted session 30.8 tok/s; `qwen-fast` dropped | overtaken by the head's sections; continued in [qwen-kernels.md](qwen-kernels.md) |
| not dated | [Tasks answered by the big model](#tasks-answered-by-the-big-model-a-small-check) | 30 of 30 solved | holds (one run of each mode) |
| 2026-11-26 to 2026-11-30 | [The head that proposes further tokens](#the-head-that-proposes-further-tokens-researched-not-in-the-engine) | the code reply 60.3 to 61.3 tok/s with it | holds (its title overtaken in the section) |
| 2026-12-01 | [The moves on the copy engine](#the-moves-on-the-copy-engine-about-3-with-the-head) | 55.3 tok/s against 53.6 | holds |
| 2026-12-02 | [The moves packed straight into VRAM](#the-moves-packed-straight-into-vram-about-3-more-with-the-head) | 63.1 tok/s against 60.9 | holds |
| 2026-11-25 and 26 | [Images](#images-researched-the-encoder-is-in-the-engine-not-yet-joined) | the encoder 2.8e-5 from the lab | the encoder holds; "not yet joined" overtaken ([docs/qwen4-vision.md](../docs/qwen4-vision.md)) |
| 2026-11-26 | [The context goes back](#the-context-goes-back-checkpoints-of-the-recurrent-state) | a changed reply read again in 0.97 s for 31.61 | holds |
| 2026-12-08 | [The going-back gate's rare failure](#the-going-back-gates-rare-failure) | with the read-back, 68 of 68 trials as the first | holds |
| 2026-12-04 | [Deeper passes where the head is sure](#deeper-passes-where-the-head-is-sure-faster-on-one-reply-not-where-it-counts) | the code reply +4.9%, the session no faster | negative (three drafts stay) |
| 2026-12-04 | [A pass's checking run, part by part](#a-passs-checking-run-part-by-part-the-cpus-experts-set-its-pace-2026-12-04) | the CPU's experts 27.8 ms of a pass | holds |
| 2026-12-04 | [The head's drafts over a list of tokens](#the-heads-drafts-over-a-list-of-tokens-faster-on-the-code-reply-not-on-prose-or-with-the-adapter-2026-12-04) | the code reply 3 to 7% faster, prose not | negative (off unless set) |
| 2026-12-04 | [Drafts copied from the context](#drafts-copied-from-the-context-a-file-written-again-at-240-toks-for-125-the-prompts-of-record-as-before-2026-12-04) | a file written again at 239.81 tok/s for 125.40 (Qwen4-35B-A3B) | holds (on where a pass is exact) |
| 2026-12-04 | [Copied drafts never waiting](#copied-drafts-never-waiting-off-by-default-on-both-models-2026-12-04) | the code reply 59.60 tok/s for 60.16 | negative (off) |
| not dated | [Not measured yet](#not-measured-yet) | five open items | overtaken in part (above) |

## The control: Qwen3.8-27B on llama.cpp, all in VRAM

Rule 2's control is the dense sibling that fits in the 16 GB card:
`unsloth/Qwen3.8-27B-GGUF`, `Qwen3.8-27B-UD-Q3_K_XL.gguf`, 13,146,393,504 bytes (12.23
GiB, 27.32B weights). It reads images and video too and has the same context.

```
tools/llama.cpp/b12675-vulkan/llama-bench.exe -m M27 -ngl 99 -p 512 -n 128 -r 1        (one rig job)
```

| llama.cpp b12675, Vulkan, every layer on the GPU | tok/s |
|---|---|
| prompt of 512 tokens | 740.4 |
| 128 tokens written | **31.8** |

One run, 2026-11-25, with other work on the PC. This is the speed the big model
has to be compared at: "a smaller model that simply fits in 16 GB VRAM, at the same speed".

**The control on our engine: not run, and not worth building.** `python lab/gguf_bytes.py M27`:
its file is another architecture (`qwen35`: 65 layers, width 5120, a dense feed-forward
of 17,408, no experts) in thirteen weight formats (IQ4_XS, IQ3_S, Q5_K, IQ3_XXS, Q3_K,
Q4_K, IQ2_S, Q6_K and others), of which the engine reads three. Running it would take a
second forward pass and ten more formats. What it could gain is bounded: every token
reads 12.59 GB of the file (all but the 0.55 GB table of token embeddings); at the rate
our kernels read fixed weights on this card (487 GB/s, below) that is 25.9 ms, 38.7
tok/s, the most any engine could do here and 22% above llama.cpp's 31.8. On the earlier
pair the two engines were equal on the model that fits (gpt-oss-20b: ours 156 tok/s,
llama.cpp about 150). So for one token a pass the control's speed is between 31.8
(measured) and 38.7 (the card's limit).

**With its own head for further tokens the control is faster than that limit**, because a
pass then yields several tokens. A repeat of the run
(`docs/qwen4-mtp.md`), unsloth's `MTP/mtp-Qwen3.8-27B-Q4_0.gguf` (1.37 GB), three drafts
a pass, thinking off, temperature 0, one rig job each:

```
PY=$PYCPU bash lab/archive/qwen27-mtp.sh NAME prose,code 128 mtp 3        (and: ... 128 none)
```

| 128 tokens written | without the head | with it | tokens a pass |
|---|---|---|---|
| prose | 30.6 | **37.9** | 2.12 |
| code | 30.7 | **61.7** | 3.50 |

(Other runs: 31.1 and 38.1, 31.0 and 61.6.) So the speed the big model has to
reach is about 38 tok/s on prose and about 60 on code, not 31.8. An earlier version of
this section said 39 tok/s would do "whatever engine runs the control": that held for one
token a pass only.

## The big model on llama.cpp: 5 tok/s

The baseline our engine has to beat on this PC. `ggml-org/Qwen3.8-Flash-Next-GGUF`,
IQ4_NL, 102 GB in a PC with 32 GB of RAM and 16 GB of VRAM: llama.cpp reads the file
through the page cache and puts whole layers on the GPU.

```
tools/llama.cpp/b12675-vulkan/llama-bench.exe -m MFLASH -ngl 8 -p 64 -n 16 -r 1        (one rig job, 62 s in all)
```

| llama.cpp b12675, Vulkan, 8 of 48 layers on the GPU | tok/s |
|---|---|
| prompt of 64 tokens | 4.3 |
| 16 tokens written | **5.1** |

One short run on 2026-11-25; no other setting
of `-ngl` was tried, and a longer run with a warm page cache may do better (for
gpt-oss-120b llama.cpp reached 8.3 tok/s after a long warm-up). It runs, so the baseline
stands and is not dropped.

## What a token of the big model reads (computed from the file's table of tensors)

From `docs/qwen4exp.md` section 12, not measured:

| | Qwen3.8-Flash-Next | gpt-oss-120b |
|---|---|---|
| fixed weights, read by every token, in VRAM | 4.61 GB | about 1.7 GB |
| routed experts a token | 1.33 GB (480 of 2.76 MB) | 1.91 GB (144 of 13.25 MB) |
| together | 5.94 GB | about 3.6 GB |
| all routed experts | 68 GB | 61 GB |
| VRAM left for experts | about 10 GB: 15% of them | about 12.7 GB: 21% |
| keys and values per position (f32) | 49 KB | 147 KB |

- **The first arithmetic counted only the experts** and called the model "lighter
  per token". In experts it is. In all it is heavier: its linear-attention layers have
  large fixed projections (44.6 MB a layer in one tensor), and every token reads 4.61 GB
  of fixed weights on the GPU. At the 540 GB/s the engine's Q8_0 kernel reaches that is
  8.5 ms a token before anything else, where gpt-oss-120b's fixed part is about 3 ms.
- So the expectation is the speed class of gpt-oss-120b on this engine (24 exact, 32 to
  35 never waiting), not better. It is an expectation until the engine runs the model.

## The text side: tokens in and out, equal to llama.cpp's

The checks below
(`engine/src/qwen.rs`, `tokenizer.rs`, `server.rs`; fixtures made by `lab/qwenfixture.py`
from llama.cpp b12675). No model of ours runs yet: the proof is token for token.

```
engine tokcheck FN engine/fixtures/qwen-texts.bin                                          (FN: the model's 11 MB first shard)
engine servecheck FN engine/fixtures/qwen-requests.json engine/fixtures/qwen-requests.bin
```

| Check | Result |
|---|---|
| texts cut into tokens as llama.cpp cuts them (code, 25 scripts, emoji, markers in text) | 237 of 237, 39,707 tokens |
| requests with tools and reasoning rendered as llama.cpp renders this model's template | 27 of 27 |
| tests | 40 |
| gpt-oss unchanged: `tokcheck`, `servecheck`, `lab/serve.py all`, the 20b hashes, Claude Code through `code.sh` | 56 of 56, 19 of 19, passes, of record, answers |

- The server picks the chat format from the file's architecture; both APIs are as they
  were above that.
- The reply reader gives llama.cpp's reasoning, text and calls on five real replies of the
  27B sibling, and only whole parameters when a reply is cut anywhere (not repeated).
- **This model's template writes a reply back exactly as the model wrote it**: of five
  replies sent back, the next request kept 71 of 71, 79 of 79, 51 of 51, 25 of 25 and 29
  of 29 tokens (not repeated). gpt-oss's ran about 50 again each turn.
- **And it keeps every turn's reasoning in the context**, where gpt-oss's drops it after
  an answer: the context fills faster. A Claude Code request with one tool is 586 tokens
  here for gpt-oss's 392.
- Where llama.cpp departs from the letter, we follow llama.cpp: no NFC on this
  vocabulary although the file asks for it; `trim` takes ASCII whitespace only; text
  parts are joined with nothing.
- **For Rule 2:** the 27B's own file carries another chat template (the quantizer's), so
  the control on its own file is prompted differently from the big model. A comparison
  on tasks has to give both the same template, or say that it did not.
- llama.cpp could not open the big model while its second shard was missing; the 27B
  has the same vocabulary and served as llama.cpp's tokenizer.
- Not tested: a Qwen model through `engine serve` (there is no forward pass yet), images.

## Stage 1: the model runs in our engine and equals the lab's reference

Commit `f66d902`, before the weight format was in; the gate was run on that
build. All fixed weights in VRAM, every layer on the GPU up to the experts'
input and the router's picks, routed experts on the CPU and read from the file at each
use (a shortcut of this stage).

```
engine check MFLASH C/expert-check-qwen.bin
engine verify MFLASH C/model-check-qwen.bin        (46 tokens of prose, one at a time; the check files are the lab's, lab/qwen4.py)
```

| The run | Result |
|---|---|
| one expert (layer 5, expert 7) against the lab's reference | off by 7.85e-7 of the largest output |
| 46 tokens against the lab's reference | all 2,208 picks of 10 experts the same; the same most likely token at 46 of 46; KL 1.3e-9; the experts' input off by at most 2.9e-6 |
| hash of record for this gate | `2287413ea8ae59ea` |
| load | 3.4 s |

- **Against llama.cpp** b12675 on the same file and tokens (the run on the merged
  main, `engine against MFLASH WARM C/qwen-ref/prose-tokens.bin
  C/qwen-ref/prose-llama-cpu.gguf C/qwen-ref/prose-llama-gpu.gguf`): KL 8.42e-4 (its CPU
  backend) and 7.09e-4 (Vulkan), the same most likely token at 46 of 46. llama.cpp's two
  backends differ from each other by 5.42e-4, so the engine is as close to llama.cpp as
  llama.cpp is to itself; the gap is llama.cpp's 8-bit activations.
- The lab's reference (`lab/qwen4.py`, merged; `selfcheck` passes) on two more prompts,
  code, 55 tokens, 55 of 55 and KL 4.0e-4; question and
  answer, 49 tokens, 47 of 49 for every pair, llama.cpp against itself included (the
  flips sit at near ties). With one deliberate mistake in a layer the reference falls to
  10 of 46 and KL 5.7: a real error looks nothing like these distances.
- **This model amplifies rounding**: rounding activations as llama.cpp does moves the
  residual by 10 to 20% at the last layer and a tenth of the mid-layer picks. So the
  tight gate is the lab's f32 reference (1e-9), not llama.cpp, and past 2,050 positions
  two correct implementations may pick different blocks to attend to.

Not repeated:
- **Speed of this stage: 2.9 tok/s**, by design slow: a token is 16 ms on the GPU, 164 ms
  reading experts from the file and 149 ms computing them in plain loops.
- **The GPU's part alone is 13.3 ms a token** (15.2 at position 2,000): 8.4 ms of it the
  8-bit products over 4.11 GB at 488 GB/s, as computed beforehand (8.5).
- **VRAM:** 6.71 GB used with keys and values for 32,768 positions: room for about 3,300
  experts.
- **A first look at how well the tiers will serve this model:** 3,300 experts chosen on
  150 tokens of Wikipedia serve 76% of the next 150 tokens' picks; with 7,000 more in RAM,
  95%. (gpt-oss-120b's VRAM serves about 55 to 60% of its reads.)
- The model document needed no correction to build from.
- Not built in this stage: the experts in the tiers (stage 2), the indexer that limits
  attention past 2,050 positions (the engine attends to all positions there), batches,
  never waiting, the server.

## Stages 2 and 3: experts in the tiers, exact: 17 to 18 tok/s

Commit `5d71af3`: the gate and the speed run on
that build. A hot set from a recorded warm-up fills what VRAM has left beside the
fixed weights, the state and the keys and values; the GPU computes the picks it holds,
the CPU the rest from RAM; a miss is read from the SSD and waited for. No moves, no
read-ahead, no batches yet, and nothing tuned.

```
engine verify MFLASH C/qwen-engine/warm-wiki-300.bin C/model-check-qwen.bin --vram-gb 9.9534
engine run MFLASH C/qwen-engine/warm-wiki-1200.bin C/qwen-ref/prose-tokens.bin --tokens 100 --ctx 32768
```

| The runs, one job | Result |
|---|---|
| 46 tokens against the lab's reference, experts in three tiers | all 2,208 picks the same, KL 1.3e-9, the same top token at 46 of 46 |
| hash of record for this gate (3,600 experts in VRAM, pinned with `--vram-gb`) | `14cda30d5048164a` |
| load, context of 32,768 | 17.4 s; VRAM 15.07 GB of 15.57; 3,021 experts in VRAM, 7,201 in RAM |
| 100 tokens written | **17.3 tok/s** (other runs: 18.2 to 18.4) |
| a token: GPU and hand-offs, SSD, CPU experts | 15.4, 23.8 and 17.8 ms |
| a token's experts by tier | VRAM 28.8%, RAM 64.8%, SSD 6.4% |
| the 46-token prompt, one token at a time | 15.0 tok/s |
| tests; gpt-oss's hashes of record on this build | 46; unchanged |

- **Three and a half times llama.cpp** on the same file (5.1 tok/s), with the same
  tokens as the reference. Below the control's speed (Qwen3.8-27B in VRAM: 31.8 tok/s).
- Where a token's 57 ms go, and what each is waiting for (not repeated):
  - **SSD, 24 ms:** 31 experts a token read in their layer's turn and waited for. Never
    waiting removes it; reading ahead shortens it.
  - **CPU, 18 ms:** 311 experts a token from RAM at RAM's speed (47 GB/s). VRAM serves
    only 28.8% of the picks because the hot set was chosen on Wikipedia and the text is
    another: chosen from the prompt itself it would serve 56.5%. Experts that follow use
    (during the prompt above all) are worth about twice VRAM's share.
  - **GPU, 15 ms:** 8.4 ms of it the 8-bit products at 487 GB/s, which is the floor; the
    rest is the mixers' awkward shapes, kernels of one workgroup, and 1,016 dispatches a
    token.
- **Prompts are read one token at a time, at 15 tok/s.** For a coding client, whose
  tokens are mostly prompt, that is the first thing to fix (in work: batches).
- **Past 2,050 positions the engine is not the model yet**: the model's attention reads
  only the blocks its indexer picks, the engine reads all. Not built.

## What each tier policy would serve, from recorded routing

Counts, not time, and no rig: `lab/qtiers.py` replays the routing the engine recorded
(`engine run --learn`) through a hot set in VRAM and an LRU cache in RAM of the engine's
sizes (3,021 and 7,201 experts at a context of 32,768). Routing is exact, so it does not
depend on the tiers that recorded it. **On the run the engine measured (the 100 tokens
after a 46-token prompt, hot set from Wikipedia) it gives the engine's own counts: VRAM
28.8%, RAM 64.8%, SSD 6.4%, 30.7 experts read a token.**

```
python lab/qtiers.py C/qwen-engine/warm-wiki-1200.bin C/qwen-engine/prose-146.bin 46
```

| Another text than the warm-up's: shares of what is written | VRAM | RAM | SSD |
|---|---|---|---|
| hot set stays (what the engine does now) | 28.8% | 64.8% | 6.4% |
| 2 moves a token, from the prompt on | 42.6% | 51.0% | 6.3% |
| the prompt read in a batch, its most picked experts moved into VRAM (1,072 moves) | 54.2% | 39.1% | 6.6% |
| the same, then 2 moves a token | 57.4% | 35.9% | 6.7% |
| the same, then 8 moves a token | 62.8% | 30.2% | 6.9% |
| hindsight's hot set | 78.7% | 15.6% | 5.7% |

| The same article (warm-up on 600 tokens, shares over the next 600) | VRAM | RAM | SSD |
|---|---|---|---|
| hot set stays | 63.8% | 30.1% | 6.1% |
| 2 or 8 moves a token | 66.0% and 66.2% | | 6.3% and 6.9% |
| hindsight's hot set | 69.4% | 24.2% | 6.5% |
| RAM's 20 GB in 3 bits (9,260 experts) | 63.8% | 32.9% | **3.3%** |
| 24 GB of RAM as stored (8,641) | 63.8% | 32.2% | 4.0% |
| 24 GB of RAM in 3 bits (11,112) | 63.8% | 34.5% | 1.7% |
| 2 GB more of VRAM for experts (3,760) | 68.9% | 26.1% | 4.9% |

| Tokens read together | Experts a layer needs, of 512 | In all |
|---|---|---|
| 8 | 44 | 5.7 GB |
| 64 | 153 | 19.8 GB |
| 256 | 254 | 32.9 GB |
| 1,024 | 345 | 44.8 GB |

What it says for the order of work:
- **Moving the prompt's experts into VRAM is worth the most**: VRAM's share of a new
  text nearly doubles, and with it the CPU's 18 ms a token falls by about 40%. Moves a
  token add 3 to 9 points more on a new text, 2 on a text the hot set already fits.
- **The SSD's share does not move with the hot set**: 6 to 7%, about 30 experts a token,
  is set by how many experts RAM holds. Exact mode pays for them in every token (24 ms
  today); what removes them is never waiting, or shortens them reading ahead, or halves
  them a smaller form in RAM or 4 GB more of it.
- **A batch is bounded by experts, not by positions**: 1,024 positions need two thirds
  of every layer's experts, 45 GB, of which RAM and VRAM hold 28 GB at best; a layer at a
  time, as gpt-oss's batch goes, a layer's 345 experts (0.95 GB) fit in RAM easily.
- One article and one short text; the counts are exact for those, the shares on other
  texts will differ.

## What routing looks like: flat weights, half-predictable picks

For ideas that would read fewer experts or read them earlier. From the lab's check file
(the experts' input and the picks at every layer of 46 tokens) and the 48 routers read
from the model file; no model run, no rig. The script recomputes the picks first and
finds the check file's at 100% of (token, layer).

```
python lab/qroute.py MFLASH C/model-check-qwen.bin C/qwen-engine/warm-wiki-1200.bin
```

| The ten experts of a layer, heaviest first | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| share of the layer's weight | 22.6% | 14.8% | 11.5% | 9.7% | 8.5% | 7.6% | 7.0% | 6.5% | 6.1% | 5.8% |

- **The weights are flat, so no expert can be skipped for being light**: 90% of a layer's
  weight needs 8.8 of the ten, in every layer. An idea that would have read fewer experts
  ("leave out the light ones") is dead before it was built.
- **The router is flat beyond the ten as well**: the ten hold 14.3% of the weight over
  all 512 experts, and the eleventh would add 0.75% where the tenth holds 0.83%. Which
  experts make the cut near rank ten is close to a coin toss. That is why rounding
  changes a tenth of the picks (above), and it suggests that replacing an expert that is
  not in memory by the next best one that is (never waiting) changes little here. To be
  measured on answers, not assumed.
- **A pick that memory does not hold is not a light one**: with the tiers as the warm-up
  leaves them, the picks not held are 29.6% of picks and carry 27.6% of the weight; 26%
  of them are among their layer's three heaviest. So "the misses do not matter" is false,
  and a mode between exact and never waiting suggests itself: wait for the SSD only when
  the missing expert is heavy, replace it when it is light.
- **A layer's picks can be half told one layer early**: the next layer's router applied
  to this layer's experts' input finds 63% of the next layer's ten (80% with a guess of
  20, 90% with 40); two layers early 54%, four 48%. Reading ahead on a guess of ten would
  hide about two thirds of exact mode's waits at the price of about as many wasted reads.
- 46 tokens of one text; the shares by rank barely move between layers, the rest may.

## The experts' bytes: kernels and one store for both models

The checks below
(`mxfp4.rs`, `store.rs`, `cpu.rs`, `kernels.rs`, `gguf.rs`, `lab/qwen_experts.py`).

- The CPU kernels are one code for both 4-bit formats (a scale and a table of 16 values
  per 32 weights); the store takes an expert's shape, format and activation from the
  file; a split model reads as one. An expert here is `down · (silu(gate·x) ⊙ (up·x))`,
  no bias, no clamp.
- In VRAM a matrix is split into its codes and its scales, as MXFP4's is, at no cost in
  bytes.

```
engine check MFLASH C/expert-check-qwen-numpy.bin        (made by: python lab/qwen_experts.py check MFLASH OUT 20 300)
engine kernels MFLASH
ssdprobe MFLASH --secs 4 raw8 line one layer
```

| | Qwen3.8-Flash-Next, IQ4_NL | gpt-oss-120b, MXFP4 |
|---|---|---|
| one expert against an independent numpy decoding | 2.53e-7 (and 8.07e-7 against the lab reference's expert) | 1.42e-6 |
| GPU, a layer's experts for one token | 10 experts, 27.6 MB, in 71 us: 390 GB/s | 4 experts, 53 MB, in 110 us: 480 GB/s |
| CPU, the same | 415 us: 66.7 GB/s | 56 to 63 GB/s (not repeated) |
| the drive on the model's file, 8 readers (not repeated) | **6.5 GB/s** | 3.0 to 3.2 GB/s |
| one expert waited for from the SSD (not repeated) | 0.65 ms | 3.57 ms |
| a layer's experts waited for (not repeated) | ten: 4.5 ms | four: 13.1 ms |

- **The freshly written file reads twice as fast as gpt-oss-120b's on the same drive.**
  That fits what section 13 of `results/archive/engine.md` suspected of gpt-oss's file, and it
  means the new model starts with the drive at full speed.
- gpt-oss unchanged, the runs: 42 tests; the hashes of record on gpt-oss-20b, on
  gpt-oss-120b `--still`, and both small-RAM gates; one chat of gpt-oss-120b before and
  after the merge in one job, 20.65 and 20.89 tok/s with identical output.
- Not built: a table of 3-bit levels for this model (`--small-ram` has run only on a
  synthetic file), kernels for a batch of positions.

## Prompts in batches, exact: 100 tok/s; and why replies gained little

In `engine/src/qwen4.rs` and `qwen4_kernels.rs` every layer runs for all of
a prompt's positions at once, through the kernels a single token uses, and each layer's
most picked experts move into VRAM as the batch passes (the older model's rule,
`tiers::bulk`). The repeats, 2026-11-25, one rig job each.

```
$E verify MFLASH C/qwen-engine/warm-wiki-300.bin C/model-check-qwen.bin --vram-gb 9 [--batch 46 --still | --batch 46]
```

| 46 tokens against the lab's reference, 3,255 experts pinned in VRAM | picks | KL | hash |
|---|---|---|---|
| one token at a time | all 2,208 the same | 1.3e-9 | `f6619eb5c28cdb77` |
| one batch, nothing moves (`--still`) | the same | 1.3e-9 | `f6619eb5c28cdb77` |
| one batch with its 939 moves | the same | 1.3e-9 | `af0aea7703ac6ea4` |

A batch and a step give the same bits because every multiply-add in the kernels is written
in one fixed order (`fma`); the step's hash moved once for that (it was `14cda30d5048164a`
with another pin), its picks and KL did not. `--vram-gb 9` is the pin now (9.9534 no
longer holds one). A long batch has no reference, so it was compared with the engine
itself: the 1,354-token prompt read one token at a time and as one batch, tiers pinned
(2,531 experts in VRAM both times), and **the 100 tokens written after it are the same**.

```
$E run MFLASH WARMQ C/qwen-engine/code.bin --tokens 100 --ctx 32768 --still --vram-gb 7 [--batch 1]     14.3 and 72.1 tok/s for the prompt
$E run MFLASH WARMQ C/qwen-engine/code.bin --tokens 100 --ctx 32768          (code.bin: the first 4,200 bytes of tiers.rs)
$E run MFLASH WARMQ C/qwen-ref/prose-tokens.bin --tokens 100 --ctx 32768
```

| With the defaults (moves on) | prompt, tok/s | reply, tok/s | the reply's experts: VRAM, RAM, SSD | a reply token, ms: GPU, SSD, CPU |
|---|---|---|---|---|
| code, 1,354 tokens in one batch | **103.3** (13.1 s) | 19.8 | 67.4%, 26.7%, 5.9% | 20.0, 20.4, 9.3 |
| prose, 46 tokens | 28.8 | 19.1 | 54.0%, 39.4%, 6.5% | 17.7, 22.1, 11.7 |
| before: one token at a time, the warm-up's hot set | 15 | 17.3 | 28.8%, 64.8%, 6.4% | 15.4, 23.8, 17.8 |

- **Prompts: 15 to 103 tok/s.** A prompt token costs 3.1 ms of GPU, 2.2 of SSD and 4.3 of
  CPU experts. Cut into pieces it is slower, since each piece reads its experts again (other
  runs: pieces of 256, 56.6 tok/s; of 512, 72.4). The control reads a prompt at
  740 tok/s.
- **The prompt's moves do what the replay said** (`lab/qtiers.py`: 54.2%): VRAM serves
  54.0% of the reply's picks after the short prose prompt, 67.4% after the long code one.
- **The reply gained 2 tok/s all the same**, for two reasons that are now the list of
  work. The SSD's 20 to 22 ms did not move, as predicted: 28 to 31 experts a token are
  read and waited for whatever VRAM holds. And the GPU's token grew by 4.6 ms for 185
  more experts: an expert in VRAM costs 25 us in a real token where the kernel alone
  takes 7 (a dispatch a layer, whatever the count).
- When the reply does not continue the prompt, the moves do not help it: after a
  Wikipedia prompt the model answered in an assistant's voice, and VRAM served 28.8% (another
  run: prompt 112 tok/s, reply 15.2).
- A batch costs VRAM: 0.57 MB a position of the longest batch allowed. 2,700 experts fit
  beside batches of up to 1,354, 2,978 beside 46, 3,022 beside single tokens.
- A batch call has a fixed cost of about 24 ms (48 round trips to the CPU), so pieces of
  one or two tokens run as steps. The head's short checking batches would pay it in full.
- The older model's gates on this build: `c1c4771a51453915`, `d8bafb6830d244c0`,
  `9a9fa6ab5cf22dd9` with `--still`, 46 tests.

## The indexer: past 2,050 positions the engine attends as the model does

Until this, the engine attended to every earlier position, which is the model only up to
position 2,050. Now every attention layer keeps an indexer key a position and a pooled
key a block of four, and a position that sees more complete blocks than the budget (512
blocks) scores them, keeps the best 512 and attends to those and the tail of its own
block (`docs/qwen4exp.md` section 7). The repeats, 2026-11-25.

The proof uses the lab's own trick: a budget of 8 positions makes the attention sparse on
a prompt of 49 tokens (`--top-k 8` in the lab and in the engine). The check
file was made again from the lab's stored pass (the stored file, byte for byte):

```
python -I lab/qwen4.py model-check C/qwen-ref/qa-k8-exact C/qwen-engine/model-check-qa-k8.bin
$E verify MFLASH C/qwen-engine/warm-wiki-300.bin C/qwen-engine/model-check-qa-k8.bin --vram-gb 9 --top-k 8 [--batch 49 --still]
```

| 49 tokens against the lab's pass with a budget of 8 | picks | KL | hash |
|---|---|---|---|
| one token at a time | all 2,352 the same | within the stored precision | `0887f49479e0968f` |
| one batch, nothing moves | the same | the same | `0887f49479e0968f` |
| without `--top-k` (the control: dense attention) | 1,462 differ, from token 11 | 0.55 | |

- The dense gate did not move (`f6619eb5c28cdb77`, a step and a batch), nor the speed: a
  1,354-token prompt at 99.9 tok/s, the reply at 19.8.
- Cost: 0.26 ms a token for the indexer's products while the attention is dense; at
  position 3,000 the selection takes 0.64 ms and the attention reads its 2,051 positions
  in 3.46 ms (not repeated). 0.25 GB of VRAM for the keys at a context of 32,768
  (2,553 experts fit beside batches of 1,354, from 2,700). The context may be 49,152 at
  most as built.

**A hot set of another size moves a pick** (2026-11-27, the same 49 tokens and check file,
`$E verify MFLASH engine/fixtures/qwen-warm-wiki-300.bin C/qwen-engine/model-check-qa-k8.bin --vram-gb G
--top-k 8 --still`, one run each but the first row's, which was run six times):

| `--vram-gb` | experts in VRAM | picks | KL from the reference | hash |
|---|---|---|---|---|
| 9 (the gate) | 3,255 | all 2,352 the same | -4.3e-9 (below zero: within the reference's stored precision) | `0887f49479e0968f` |
| 9, `--batch 49` | 3,255 | the same | -4.3e-9 | `0887f49479e0968f` |
| 9, without `--still` | 3,255, and 94 moved in | the same | -4.3e-9 | `9119748b2600bace` |
| 8.9 | 3,219 | 1 differs, at token 45, layer 47 | 5.5e-5 | `3eec4665eb036f08` |
| 8.5 | 3,074 | all the same | -4.3e-9 | `d49248a8f9da39c9` |

An expert is the same weights wherever it is, but the GPU's kernel and the CPU's add its
products in another order, so where an expert is computed moves the last bits of a sum. On this
text two experts of one layer stand that close at token 45: with 36 experts fewer in VRAM the
other one is picked, and the KL of those last positions is what the average shows. Exact mode
computes every expert from its own weights and never stands one in; its picks are the
reference's except at such a tie. The gate holds for its hot set: once, started a second after
another run had ended, a run at 9 gave 3 other picks from token 43 on (KL 3.4e-7,
`254a6979c14ea66a`) and the gate's hash on every repeat. Its load lines were not kept; the
engine prints "the hot set is NOT pinned" when VRAM has no room for all that `--vram-gb` asks
for, which is what that run most likely printed. No control was run.

**At the file's own budget, on 2,150 tokens** (2026-11-25). The lab's pass
over the first 2,150 tokens of the Wikipedia text took 7 rig jobs and 8 GB of state; its
check file is 4.25 GB (all deleted afterwards; the routing is kept in
`C/qwen-long/wiki-2150-routing.npz`).

```
python -I lab/qwen4.py run MFLASH C/qwen-long/wiki-2150-tokens.json STATE 105        (until done), then model-check STATE CHECK.bin
$E verify MFLASH C/qwen-engine/warm-wiki-300.bin CHECK.bin --vram-gb 9 --ram-gb 12 --still --batch 64      (and --batch 1)
```

| 2,150 tokens, the engine against the lab | |
|---|---|
| picks | 158 of 103,200 differ; **none in the first 1,845 tokens** (88,560 picks) |
| most likely token | the same at 2,148 of 2,150 positions |
| KL | 2.3e-5 on average over all positions |
| one token at a time and batches of 64 | the same bits (`d9ce10592763764f`), the same 158 picks |

- **The first difference is a tie, not a defect.** At token 1,845, layer 21, the lab's tenth
  expert and its eleventh have weights 0.007611708 and 0.007611700, one part in a million
  apart: the smallest gap of that layer in the whole text. The engine took the eleventh.
  From there the two runs are two courses of the same model: the swapped expert changes
  the stream, the recurrent layers remember it, and about 1% of the later picks differ.
- It is not the indexer: the tie comes 206 positions before the indexer first acts, the
  share of differing picks does not jump at 2,051 (0.68% in positions 1,750 to 1,999,
  1.06% in 2,000 to 2,149), and the KL of the last 99 positions cannot exceed 5e-4 on
  average (the control without an indexer: 0.55).
- A perturbation ten times smaller than the engine's distance does not find that tie: the
  lab against itself with the rotary angles computed in f32, as transformers computes
  them, instead of f64 (a layer's output moves by 1e-7): 0 of 103,200 picks differ, KL
  7e-12. So this model is not chaotic under rounding; it has cliffs at near ties, and two
  f32 implementations a few 1e-6 apart meet one about once in 100,000 picks.
- What "exact" means on a long text, then: the same picks until the first near tie, the
  same bits between the engine's own step and batch always. A gate on a long text counts
  picks before the first difference and looks at the gap there.
- The largest difference of h' that `verify` prints (5.1e-4 at token 1,210) is that token,
  not the engine: the lab against its own perturbed pass shows 9.0e-4 at the same token.

## What never waiting would stand in for, from the long pass's routing

Counts and weights, no clock, no rig: `lab/qnowait.py` replays the exact lab pass over
2,150 tokens (its picks and the weight of each, kept in `C/qwen-long/wiki-2150-routing.npz`).
The first 1,000 tokens are a prompt (VRAM takes its 2,700 most picked experts, RAM 7,201
by last use); the other 1,150 are written one at a time; a missing expert is in RAM from
the next token on. The routing is the exact model's: a mode that stands in for experts
would route a little differently after the first one.

```
python lab/qnowait.py C/qwen-long/wiki-2150-routing.npz 1000
```

| | waits a token | stand-ins a token | a layer loses of its weight | layers losing over 20% | over 50% |
|---|---|---|---|---|---|
| exact | 31.5 | 0 | 0 | 0 | 0 |
| never waiting | 0 | 31.5 (6.6% of picks) | 5.25% | 6.43% | 0.43% |
| but waiting for the heaviest missing one | 1.1 | 30.4 | 4.79% | 5.12% | 0.15% |
| but for the 3 heaviest | 4.4 | 27.1 | 3.94% | 2.68% | 0.01% |
| but for the 5 heaviest | 9.2 | 22.3 | 3.03% | 1.01% | 0.00% |

- The exact row is the engine's own count on its runs (28 to 31 experts a token).
- Never waiting gives up 5% of a layer's weight on average, and in one layer of 16 more
  than a fifth of it.
- Waiting only when the missing expert is among its layer's three heaviest keeps 86% of
  the time (4.4 waits for 31.5) and all but removes the layers that lose most of their
  weight. A candidate if plain never waiting turns out too far from exact.

## Never waiting for the SSD: 28 to 30 tok/s, and how far it is from exact

While writing, a pick whose expert is in neither VRAM nor RAM does not wait for the SSD:
the best expert that memory holds stands in for it with its own weight, the missing one is
read behind and is held from the next token on; only a layer's heaviest missing pick is
waited for. Prompts stay exact. `--no-wait 0` on `run`, `chat` and `serve`
(`--stand 0|1|2`, `--wait-heaviest N`, `--wanted W` for the rule's other forms); the word
`qwen` of `chat.sh`, `code.sh` and the launcher window (`qwen-exact` is exact). The
repeats, 2026-11-25, one rig job a text.

The mode's check is its distance from exact on the same tokens: an exact run keeps the 250
tokens it writes and their logits, and the mode then writes those tokens.

```
$E run MFLASH WARMQ C/qwen-engine/code.bin --tokens 250 --ctx 32768 --save KEPT.bin          (prose: C/qwen-ref/prose-tokens.bin)
$E run MFLASH WARMQ C/qwen-engine/code.bin --ctx 32768 --follow KEPT.bin --no-wait 0
```

| 250 tokens after | exact, tok/s | never waiting, tok/s | the same most likely token | KL | a token never waiting, ms: GPU, CPU, SSD |
|---|---|---|---|---|---|
| the code prompt (1,354 tokens) | 19.1 | **29.5** | 96.4% of 249 | 2.3e-2 | 21.0, 10.3, 2.0 |
| the prose prompt (46 tokens) | 17.6 | **28.3** | 92.8% | 2.9e-2 | 18.6, 14.2, 2.0 |

The rule was chosen by measurement (not repeated, the same check; KL after the code
prompt, after the prose prompt):

| what stands in for a missing expert | KL, code | KL, prose | cost in speed |
|---|---|---|---|
| the best held expert, its own weight (the older model's rule) | 2.3e-2 | 6.2e-2 | |
| nothing, the other nine rescaled | 5.2e-2 | 6.1e-2 | |
| nothing, weights as they were | 3.4e-2 | 5.7e-2 | |
| the best held, and the layer's heaviest missing pick waited for (**the default**) | 2.3e-2 to 2.5e-2 | 2.6e-2 | 3% |
| the best held, the three heaviest waited for | 1.3e-2 | 2.6e-2 | 9% |

- **Half as fast again**: the SSD's 21 to 24 ms a token fall to 2. The GPU's part is now
  the largest (19 to 21 ms), then the CPU's experts (10 to 14).
- **How far**: the most likely token is exact's at 93 to 96% of positions, and the KL of 2
  to 3e-2 is the upper end of what llama.cpp's own rounding gives on this model (4e-4 to
  3e-2 a position). Whether answers suffer is for tasks to say (below).
- The mode's counters agree with the replay of recorded routing (`lab/qnowait.py`): 0.9 to
  1.1 waits a token for the heaviest (replay: 1.1), 6.4 to 6.9% of picks stood in for
  (6.6%).
- Through the server (`code.sh`'s second half with `--no-wait 0`): Claude
  Code reads the note and answers from it; replies at 20.8 and 23.9 tok/s where exact
  wrote 12 to 12.6 and 17.5 to 18; `engine chat`: a 238-token reply at 25.3 tok/s.
- **Repeatable when the hot set is the same** (corrected the same evening; an earlier
  version of this line said the mode does not repeat). The runs that differed (232 and
  231 of 249; an exact batch with moves 5e-13 apart) had been started with `--vram-gb 9`,
  which pins nothing at a context of 32,768: VRAM has room for about 7 GB of experts
  there, so the hot set was whatever fitted at that load, one expert more or less. With a
  pin that holds (`--vram-gb 7`: 2,531 experts) two runs give the same bits layer by
  layer, 2,398 moves included (: 2,989 lines of `KEYHOLE_TRACE`, the same),
  and never waiting too (the pair at 6.5 GB): an expert counts as held from the
  moment its read starts, not from when it arrives. In daily use the hot set is not
  pinned, so two sessions differ in their last bits, as two loads always did.
- A prompt's embedding rows are now read on 16 handles at once: the 1,354-token prompt at
  123 tok/s (from 100).

## 24 GB of RAM for the experts instead of 20

The launchers' setting since 2026-11-25. The runs, one rig job, 100
tokens after the code prompt:

```
$E run MFLASH WARMQ C/qwen-engine/code.bin --tokens 100 --ctx 32768 --ram-gb 24 [--no-wait 0]
```

| | experts RAM holds | exact, tok/s | experts a token read from the SSD | the SSD's part | never waiting, tok/s | picks stood in for |
|---|---|---|---|---|---|---|
| 20 GB | 7,201 | 19.8 | 28 to 29 | 20.4 ms | 29.5 | 6.8% |
| 24 GB | 8,642 | **21.1** | 23.0 | 17.0 ms | **31.7** | 4.8% |

The memory locks, and 24.6 GB were free again after the run. The replay of recorded
routing had said 6.1% of picks from the SSD would become 4.0% (`lab/qtiers.py`); measured:
5.9% to 4.8%. Never waiting gains twice: it is faster and nearer to exact, with a third
fewer stand-ins. It leaves about 7 GB for Windows and everything else while the model
runs.

## Exact mode's SSD part: what was gained, and what the drive will not give

The aim here is exact mode's speed, and its largest part was the wait for the
SSD. The repeats at 24 GB of RAM, 250
tokens, one rig job a pair (2026-11-25).

```
$E run MFLASH WARMQ C/qwen-engine/code.bin --tokens 250 --ctx 32768 --ram-gb 24 [--no-wait 0]     (prose: C/qwen-ref/prose-tokens.bin)
```

| 250 tokens at 24 GB | exact before | exact now | a token now, ms: GPU, SSD, CPU | never waiting now |
|---|---|---|---|---|
| after the code prompt | 20.9 tok/s | **21.5** (another run: 22.3) | 20.4, 15.7, 10.2 | 31.7 |
| after the prose prompt | 20.3 | **21.6** (22.2) | 18.0, 13.8, 14.3 | 29.2 |

**What stays in the engine:** a layer asks for its missing experts the moment its picks
are known, computes the experts memory holds while those are on their way, and computes
the late ones last (the sum is still added in pick order: no number changes, the gates
are as they were). 3 to 4 ms of the SSD's part.

**What is left is the drive.** A layer that misses n experts waits 0.23 + 0.47 n ms: an
expert is 2.76 MB and the drive gives 4 GB/s for one and 5.8 for ten
(`ssdprobe MFLASH --ram-gb 4 --secs 3 one each2 each3 each5 layer`). The store adds
nothing (5 us from a read's end to the waiting thread). A token misses 25 experts in 16
layers at 24 GB (33 at 20 GB): 16 x 0.03 + 25 x 0.47 = 12.2 ms computed, 12.4 to 15.7
measured.

**What was tried, measured and taken out again** (not repeated; its commit 3d06bc9
holds the code):

| idea | result |
|---|---|
| a file with each expert in one piece (68 GB on C: were allowed for it) | **not written**: one read of 2,764,800 bytes takes 0.77 to 0.85 ms where three of 921,600 take 0.70 to 0.79. The time is bytes over the drive's rate, however they are asked for |
| reading ahead on the next layer's router | the router finds the picks (62% of the next ten) but not the misses: of the experts it names that RAM lacks, 18 to 31% are then picked. Reading 5 a layer ahead: 20.3 tok/s for 21.6; 10 and 10 two layers ahead: 14.0 for 20.3 |
| guessing from what the same token used last time | 2.2 of 25.6 misses caught for 11.8 reads (simulated) |
| reading ahead the router's runners-up (its 11th to 20th, recorded with `KEYHOLE_SCORES`), in the drive's idle time | 10 to 17% fewer waits if a read ahead never delays a waited one (+4 to 6%); -0.1 to +0.2 tok/s at best with what the drive measured for a waited read beside reads ahead; replayed (`results/qwen-ahead.md`, 2026-11-27) |
| other rules for what leaves RAM | at best 10% fewer reads (uses that fade); a later study found 14% (`results/qwen-keep.md`: uses that fade, weighed against the time unused), to be built. With foreknowledge 60% fewer: most misses are experts RAM had and let go, and nothing tried tells which to keep (`python lab/qram.py C/qwen-long/wiki-2150-routing.npz 1000`) |

So the estimate made before (the SSD's part under 8 ms, 26 to 28 tok/s exact) was
wrong: the wait is not a matter of when reads are asked for but of how many bytes the
drive must deliver, and that follows from how many experts memory holds.

**What would move it:** more experts held (20 to 24 GB of RAM took 33 misses a token to
25; the keys and values of old positions kept in RAM would give VRAM 1.6 GB, 580 experts);
a second drive carrying half of each expert (0.47 n would become about 0.24 n if it is as
fast: computed, not measured; it would need 68 GB written to F:, which is not to be done);
and, outside this PC, memory: with 64 GB of RAM nearly every expert a text uses would be
held and exact mode would run at never waiting's speed. Also seen: over a long reply VRAM's
share falls (62% over 250 tokens, 47% over 900), since a step moves nothing into VRAM: 4
ms a token of CPU by then (a step moves experts since the next section).

## A token outside the drive: the GPU's part, short runs, a step's moves

After the SSD's part (main 2d39154, 2026-11-25, night); the
repeats on that build, 24 GB of RAM, 250 tokens, the hot set not pinned (the
launchers' way), one rig job for three or four runs.

```
$E run MFLASH WARMQ C/qwen-engine/code.bin --tokens 250 --ctx 32768 --ram-gb 24 [--moves N] [--no-wait 0]     (prose: C/qwen-ref/prose-tokens.bin)
KEYHOLE_TIMES=1 $E run ...                                  the GPU's and the CPU's clocks
```

| 250 tokens at 24 GB | exact before | exact now | a token now, ms: GPU, SSD, CPU | never waiting before | now |
|---|---|---|---|---|---|
| after the code prompt | 21.5 tok/s | **22.8 to 23.5** (eight runs) | 18.0 to 18.2, 13.7 to 15.7, 9.7 to 11.0 | 31.7 | **34.0** |
| after the prose prompt | 21.6 | **21.2 to 23.2** (six runs) | 15.3 to 15.7, 12.7 to 16.1, 13.0 to 15.7 | 29.2 | **33.1** |

**What was built.** The router's picks are ranked four logits at a time, two experts a
thread (3.39 to 1.32 ms a token). The routers and the indexer's projections are read as
bf16, which is what their values are (the same numbers to the bit; 165 MB of VRAM back,
about 60 experts). The GPU's part of a token is 2.3 ms shorter in every run (20.4 to 18.1
on code, 18.0 to 15.5 on prose). A run of up to 8 positions goes through the step's
hand-off and a step moves experts (both below).

**Where a token's time goes** (the code reply, exact; two runs the same
to 0.3 ms). On the GPU's clock, Vulkan timestamps around each layer's parts: the layers up
to their picks 14.9 ms, their shared and VRAM experts 4.5 (41 us a layer and **8.0 us a
VRAM expert**, what the kernels take alone: the 25 us this file used before were a
misreading of a reply's growth), idle until the CPU's sums 25.0, the output 1.3. On the
CPU's clock: encoding and submitting 4.3 (never late: no layer's picks were there before
it asked), idle until the picks 12.6, the experts that are there 8.3 (39 us a call, the
workers' wake-up, and 48 us an expert: 2.76 MB at the memory's rate), waiting for reads
17.1, the rest 2.4. So a token is the GPU's layers, then the CPU's experts and the drive,
one after the other 48 times, and of the GPU's 14.9 ms 8.4 are the fixed Q8_0 weights at
489 GB/s: bytes at the card's rate. Tried and dropped: the output matrix in
two steps (the 4-bit kernels read 240 to 300 GB/s where Q8_0 reads 524, so half the bytes
take as long), products of 8 rows a workgroup in a step, workgroup memory left unzeroed.

**Short runs.** A run of up to 8 positions goes layer by layer through the step's events,
every position's output at once, instead of a batch's 48 round trips; each position gets
a step's bits (`verify --batch 2`, `4`, `8 --still`: the step's hash). The prose prompt,
hot set pinned and still (`run ... --still --vram-gb 7 --batch N`), the run:

| run of | tok/s | GPU and hand-offs a run | CPU experts a token | SSD a token |
|---|---|---|---|---|
| 1 (a step) | 17.7 (not repeated) | 15.3 ms | 16.5 | |
| 2 | 21.2 | 22.4 | 14.2 | 21.9 |
| 4 | 27.2 | 24.0 | 11.7 | 19.0 |
| 8 | 31.3 | 26.4 | 10.5 | 18.1 |

(Before, a piece of 4 took 52 ms of GPU and hand-offs and one of 8 56.) A second position
costs the GPU 7 ms and the next six 4 together; the CPU's part of a position falls to
0.71 at 4 and 0.64 at 8, the experts its neighbours share. This is the cost of the head's
checking runs (`docs/qwen4-mtp.md` section 13).

**A step's moves** (`--moves N`, default 2; `--still`: none; never waiting: none). Behind
the output, the token's pick in RAM used most lately takes the place of its layer's VRAM
expert used least lately (`tiers::trades`, as gpt-oss); the one that leaves is read back
into RAM, not waited for. Two runs with the hot set pinned repeat to the bit with moves on
(`KEYHOLE_TRACE`, 2,989 lines the same). In one rig job each, 0, 1, 2 and 4 moves a token:

| moves a token | 0 | 1 | 2 | 4 |
|---|---|---|---|---|
| code: VRAM's share of the picks | 63.3% | 65.4% | 66.5% | 67.1% |
| code: tok/s | 23.15 | 23.26 | 23.34 | 23.10 |
| prose: VRAM's share | 44.5% | 49.3% | 52.0% | 55.5% |
| prose: tok/s | 21.16 | 23.14 | 23.08 | 22.73 |

VRAM's share rises as the replay said it would; the speed of 250 tokens does not show it.
**The first reading was wrong:** a first pair of runs had the SSD's part 1 to 3 ms
higher with moves, and the dose test above took that back (the same flags gave prose
23.24 and 21.16 tok/s in two jobs). The GPU's part repeats to 0.2 ms; the drive's and the
CPU's parts move by one to two milliseconds between runs of the same thing, most likely
because other work on the PC (lab scripts) takes a core that
a worker thread then shares. A difference under about 0.5 tok/s is not one unless it
shows in the parts that do not vary. By the shares, two moves are worth 0.3 ms a token on
code and 1 ms on prose at 250 tokens, more over a long reply, where VRAM's share fell
before (62% over 250 tokens, 47% over 900). A 900-token reply after the code
prompt (hot set pinned): 19.86 tok/s and 46.8% of the picks in VRAM without moves, 19.92
and 53.3% with two: 0.8 ms less of the CPU, hidden in the speed by the drive's part.

**Through the server after the merge** (: Claude Code, `--bare`, the Read
tool only, through `code.sh`'s second half with the launchers' flags, `--ram-gb 24` and
for `qwen` `--no-wait 0`; 2,680 experts in VRAM). It reads the note and answers "The
colour of the day is **teal**" in both modes.

| launcher's word | request 1: 709 prompt tokens | written | request 2: 27 new tokens | written |
|---|---|---|---|---|
| `qwen` (never waiting) | 7.81 s (90.8 tok/s) | 51 at 24.0 tok/s | 0.88 s | 21 at 28.5 tok/s |
| `qwen-exact` | 7.93 s (89.4 tok/s) | 68 at 15.3 tok/s | 0.84 s | 25 at 22.7 tok/s |

A request's first tokens are slower than a long reply's (the experts of a new text are
not yet where they will be). The 27 new tokens of request 2 take as long as 27 written
ones: a prompt is routed exactly in both modes, and a short piece's missing experts are
all waited for (a long batch shares them among its positions).

## A long prompt: a quarter faster, and the drive under it

Prompt reading (main 93a8dc2, 2026-11-26). Its measure
on the 1,354-token code prompt, cold, hot set pinned at 2,350 experts, 24 GB, main's
engine and the new one in the same jobs; the check is the scripted session
(`results/client.md`).

| a cold prompt | before | now |
|---|---|---|
| 1,354 tokens of code | 117 to 125 tok/s | **148 to 155** |
| 2,743 tokens of the encyclopedia | 129.0 | 149.8 |
| the scripted session's reading, never waiting | 49.3 to 50.1 s | **45.0 s** |

- **What was built.** A piece of 512 positions or more computes its experts on the GPU by
  expert, one read of an expert for up to 8 of its positions (2.9 us a position on the
  GPU's clock, 8 in a step): VRAM's experts, and through a scratch those of RAM that 32
  positions or more picked. The scratch and the results live in mixer buffers that are
  idle between a layer's router and the next layer: nothing is taken from the hot set.
  Such a piece reads ahead ten guesses a position for the next layer, a tenth of them for
  nothing. Its bits are not a step's, so shorter pieces go the old way (`--long N`,
  `--scratch-from N`); its gate is the picks and the KL (all 2,208, 1.3e-9, the run
  with every RAM expert through the scratch).
- **Why not twice, as computed before.** Two things measured. The GPU's
  fixed part of a batch is 63 ms a layer, not 22 (2.23 ms a position: Q8_0 products 1.39,
  arithmetic there at 3.7 T multiply-adds a second). And **under the CPU's time sat the
  drive**: 1,354 positions pick 405 of a layer's 512 experts, 19,440 in all (54 GB of the
  file's 68); 13,700 of them are read, 38 GB, 6.5 of the 9.0 seconds the prompt now
  takes. Taking the CPU's work away only uncovers that wait. The floor for such a prompt
  with this drive is about 190 tok/s; the experts picked by few positions each must come
  off the SSD whatever computes them, in exact routing.
- A layer of that prompt now takes 176 ms: 79 until its picks are read back, 15 the
  batch's moves, 15 the scratch, 67 the CPU's experts and their reads.
- **RAM kept by worth is on** (`store.keep_by_worth(400)`; `--keep lru` for the old rule).
  On the two 250-token replies of record it is worth a few percent either way (reads a
  token: code 25.5 by worth and 26.4 by last use, prose 26.8 and 26.4; never waiting's
  picks not held 5.3 and 5.4%, 5.6 and 5.4%): not the study's 14%, whose texts are long
  and whose counts had time to form. Left on; the gates do not move with it.
- **The long way, checked past 2,050 positions** (2026-11-26; the runs and scripts in
  `C/qwen-review3/`). The
  2,743-token encyclopedia prompt in pieces of 1,024, the third piece 695 positions from
  2,048, the hot set pinned (`--vram-gb 7`), moves on:

  ```
  $E run MFLASH WARMQ C/qwen-engine/wiki-tokens.bin --batch 1024 --vram-gb 7 --tokens 40 --learn OUT.bin [--long 100000 for the old way]
  ```

  The long way gives the lab's picks at all 103,200 picks of the first 2,150 positions
  (`C/qwen-long/wiki-2150-routing.npz`), the 4,800 past 2,050 among them, repeats to the
  bit, and writes the same 40 tokens as the old way (the same most likely token at 39 of
  39, KL 3.8e-4). The old way parts from the lab at 169 tenth picks with these settings:
  its own near ties. Not repeated.
- **What that check found, mended since (main a21edf9):** after a restart the counts of
  written uses were not put back, so a reply that never waits no longer repeated
  (confirmed by a run; exact output was not affected): what was written is now forgotten
  with the context. In a long piece an expert that went through the scratch and was then
  moved into VRAM was read a second time (up to 887 extra reads on that prompt): mended,
  and no faster for it on the two cold prompts (149.3 and 148.7 tok/s for 145.5 and
  149.4; 134.6 and 136.1 for 138.0 and 135.2: the runs). The long way counted
  such experts' picks as RAM's; the rule for written uses compared by a factor of 1,000
  that a long piece could pass. `verify --steps N` is the new gate of a piece's trades
  by written counts with experts moved (: all 2,208 picks, 1,709 moved).

## Real sessions: a reply starts with the wrong experts in VRAM

Every speed above is of a reply that continues the text of its prompt (code after code,
prose after prose). A session of Claude Code is not like that: the model reads a tool
result and then writes something of another kind. The run, 2026-11-26, after a
real session had written at 22 to 27 tok/s where the code reply gives 34:

```
KEYHOLE_TIMES=1 $E run MFLASH WARMQ C/qwen-keep/chat.bin --tokens 150 --ctx 32768 --ram-gb 24 [--no-wait 0]
```

(`chat.bin`: the keep study's hand-built session of 10,000 tokens in the model's chat
format: a system prompt with tools, questions, calls, results (a shell script, lines of a
document, Rust, Python), answers. The 150 tokens the model then wrote were a further tool
result of numbered Rust lines.)

| after 10,000 tokens of a mixed session | the prompt | 150 tokens written | picks from VRAM, RAM, SSD | a token, ms: GPU, SSD, CPU |
|---|---|---|---|---|
| exact | 87.7 s, 114 tok/s | **16.0 tok/s** | 24.1%, 67.5%, 8.3% (39.9 reads) | 19.2, 22.8, 19.7 |
| never waiting | 89.6 s, 112 tok/s | **23.3 tok/s** | 20.0%, 79.7%, 0.3% (7.4% stood in) | 19.6, 1.9, 20.8 |
| for comparison, 250 tokens after the code prompt, exact / never waiting | | 23.2 / 34.0 | 66%, 28%, 5% | 18.1, 13.8, 10.3 |

- **The long context itself costs little:** on the GPU's clock the layers up to their
  picks take 17.4 ms at 10,000 positions where they take 14.9 at 1,600 (the attention over
  its 2,051 selected positions and the selection): 2.4 ms a token.
- **The loss is the experts' places.** VRAM serves a fifth to a quarter of the picks
  instead of two thirds, so the CPU computes twice as many experts (16.6 to 19.9 ms a
  token at 46 to 48 us each) and exact mode reads 40 experts a token instead of 25. A
  batch's piece sets VRAM by its own counts, the model then writes text of another kind,
  and a step's two moves a token catch up slowly (300 moves in 150 tokens, of 2,680 slots).

**What should VRAM hold when the model writes?** Replays of recorded routing, no clock
(the scratch scripts on the keep study's recordings; VRAM 2,560 slots, a layer
keeping its number of slots):

- *Counting recent tokens more does not help much.* Texts cut at many places, the hot set
  chosen at the cut, VRAM's share of the next 150 tokens' picks: by the last piece's
  counts (today) 45.3% on the session, 58 to 62% on code, prose and a document; by counts
  fading to half in 100 tokens 48.3% and 58 to 65%; by the next 250 tokens' own counts,
  which nobody knows, 60.7% and 67 to 73%.
- *Keeping what the model's own turns used does.* The session replayed as a server sees
  it (what is not an assistant turn arrives as prompt pieces whose batch trades by its
  counts; the ten assistant turns, 1,083 tokens, are written with a step's moves), VRAM's
  share of the written picks:

| rule for the hot set | share of the written picks | of each turn's first 50 tokens |
|---|---|---|
| today: a piece trades by its counts; two moves a token written | 33.3% | 31.0% |
| the same without moves; with four moves | 29.2%; 36.2% | 29.4%; 32.2% |
| a piece trades nothing; two moves (the warm-up's hot set to begin with) | 30.2% | 29.6% |
| the warm-up's hot set, never changed | 9.8% | 10.2% |
| **after a piece: the experts written tokens used most, then the piece's; two moves** | **42.6%** | **43.9%** |
| half the slots by what was written, half by the piece | 38.0% | 38.5% |
| VRAM set once to what all the turns will use (nobody knows it), pieces trade nothing | 48.1% | 49.5% |
| the same start, today's pieces | 33.3% | 31.0% |

  Nine points, about 1.7 ms of a token at 38 us a pick moved from the CPU to VRAM, and a
  warm-up recorded from what the model writes in sessions would give the first replies
  what the later ones learn (the encyclopedia warm-up gives a reply 10%). One session of
  ten short turns, hand-built: a direction, not a number to quote. To be built in the
  batch's trades and measured on a scripted conversation.

**Built: places in VRAM kept for what written tokens used** (main e544fb3). In a piece's trades every expert a written token used outranks every expert
none used, and among them the count decides; a step's moves are unchanged
(`KEYHOLE_WRITTEN=0`: the old trades; `KEYHOLE_TURNS=1`: at each prompt, where the tokens
written before it found their experts). The scripted session (`results/client.md`, "A
scripted session"), never waiting, one run each way and the short one:

| the scripted session, never waiting | VRAM's share of the written picks | written, tok/s | reading |
|---|---|---|---|
| the old trades | 35.5% (a request: 40.7 34.2 34.2 36.8 33.8 38.4 45.8) | 24.9 | 46.4 s |
| written uses first | **40.6%** (40.9 59.9 33.0 44.2 37.2 41.9 42.1) | 25.5 | 43.5 s |
| written uses first, the first five requests, again | 40.8 60.0 34.3 53.4 | 25.5 | 39.0 s (40.1 s before) |

- **It is less than the replay above promised** (42.6 for 33.3), and the study says so.
  The reply after the 2,107-token file finds 59.9% for 34.2: that is the case the rule is
  made for. A reply of another kind than what was written before it finds no more than
  before (33.0 for 34.2).
- Five points of the picks are 24 experts a token moved from the CPU (47 us) to VRAM (8):
  about 1 ms of 40, which is the 2% the speed shows, inside what two runs differ by.
- Where a request's share is high the speed is: the second request wrote at 27.3
  tok/s with 60.0% of its picks in VRAM, where it wrote at 23.7 with the old trades.

**The study of the same question: it is the moves, not the rule** (a lab study,
`results/qwen-hot.md`, main 18181f0; a replay over ten sessions, two real ones
among those held out; counts, nothing on the rig; its first rows run twice).
VRAM's share of the written picks, sessions held out and the real session:

| | held out | the real session |
|---|---|---|
| never waiting as it is: a step moves nothing | 28.6% | 16.4% |
| exact as it is: 2 moves a token | 41.3% | 47.5% |
| 4 moves a token | 45.6% | 52.9% |
| **8 moves a token** | **50.0%** | **57.0%** |
| 8 moves, with written uses first in a piece (the rule built above) | 51.5% | 57.0% |
| a hot set chosen with hindsight for each reply | 61.1% | 54.9% |

- **Never waiting, a step moves nothing, and that was decided on the wrong benchmark:**
  on the reply that continues its code prompt VRAM already serves 60 to 66% and moves
  gained nothing (32.7 tok/s without, 31.9 and 32.3 with 2 and 4). In a session the hot
  set a tool result leaves is never corrected through the reply: 16% of the picks from
  VRAM through replies of 231 to 4,096 tokens, in the mode the launcher starts.
- What is counted hardly matters once the moves are there: the rule built above adds 1.5
  points at 8 moves, a rule by the kind of token 1.4, other scores for a step half a point.
- The warm-up file does not matter under today's rule (0.3 to 0.5 points at 8 moves). A
  rule by kind whose counts are seeded from 1,000 written tokens of other sessions gives
  a coding session's first reply 17 to 19 points and takes 14.6 from a session of another
  kind: specified in the study, not recommended before the moves are measured.
- **Built: a step moves experts when never waiting too, 8 a token** (main
  a21edf9; exact mode keeps 2). The scripted session, never waiting, one run each and a
  second at the new default:

  | moves a token | VRAM's share of the written picks | written, tok/s | picks stood in for |
  |---|---|---|---|
  | 0 | 40.1% | 25.7 | 9.8% |
  | 4 | 47.4% | 26.5 | 9.6% |
  | 8 | 49.7% | 27.3 | 8.9% |
  | 8, the default, again | 52% (a reply 49.3 to 61.2) | 26.0 (a request 24.8 to 27.6) | 6.0 to 9.4% a reply |

  **About one token a second: real, and less than the replay promised** (28.6 to 50.0% of
  the picks), because places kept for written uses had already raised the start to 40%.
  Ten points of the picks are 2.3 ms of a token's 38.9. 16 moves gave no more. The mode's
  check on the replies of record, 0 and 8 moves: the same most likely token as exact at
  244 and 240 of 249 positions (code), 233 and 233 (prose). The leavers are read back
  behind the next token's own reads (at once they held the drive: 3.0 ms a token for
  1.0). Exact mode at 8 moves is slower on every request: each leaver is a read on a
  drive the token waits for.
- In a session never waiting stands in for 6 to 10% of a reply's picks, where the code
  reply of record has 5.3%: the status window shows it.

## A written token kernel by kernel: the first rewrite (in work)

A written token profiled on the
GPU, and what runs above its floor rewritten, one small proven change at a time (the full
record is `results/qwen-kernels.md`; its benchmark and outputs are in
`C/qwen-kernels/`). So far, the numbers:

- **The card reads at 565 GB/s** (a plain read over 0.4 to 4 GB, 98% of its rated 576);
  the fixed weights' 488 GB/s was never its limit. The step's Q8_0 kernel alone reaches
  547 to 561 GB/s on large matrices and 376 to 444 on the smallest.
- **Where the 15 ms up to the picks go** (context 2,000; ms a token): the attention's
  `attend` 2.87 at 34 GB/s where its bytes would allow 0.18 (3.90 at 10,000 positions);
  the linear layers' six products 4.06 where alone they take 2.96; the router's picks
  1.37 for almost no bytes; the small kernels about 2 together; a new command buffer a
  layer and the copy of the CPU's sum 2.45 when the CPU's part takes nothing (0.5 to 0.7
  when the CPU is the slower side).
- **The first rewrite, on main 301183b:** the VRAM experts' kernels copied each
  position's Routed into a private variable, which slowed them and the next layer's
  products. Read where it is used (seven lines, the same bits): on the real engine the
  layers up to their picks 14.87 to 13.27 ms, the shared and VRAM experts 4.63 to 2.94,
  a VRAM expert 8.0 to 5.6 us, the code reply 32.28 to 34.89 tok/s never waiting. The
  scripted session: **27.6 tok/s written, where it was 26.0** (both
  hashes unchanged, 63 tests):

  ```
  KEYHOLE_TURNS=1 bash lab/session.sh qwen session C/session/lead-qwen-k1
  ```
- **The second rewrite, on main 40c1df9:** the attention computed every score three
  times (for the maximum, the sum and the numerators). Computed once and kept in
  workgroup memory, every addition in its old order (the same bits; the budget-of-8
  hash, whose attention is sparse, holds too): the kernel alone 2.77 to 0.79 ms a token
  at position 2,000 and 3.64 to 0.89 at 17,000; on the real engine the layers up to
  their picks 15.14 to 12.57 ms after a 2,743-token prompt. The run of the
  scripted session: **29.1 tok/s written** (`C/session/lead-qwen-k2`), reading 42.5 s
  for 45.5.

| the scripted session, never waiting (one each) | written, tok/s |
|---|---|
| before a step's moves when never waiting | 24.7 to 25.5 |
| with them (a21edf9) | 26.0 |
| Routed read where it is used (301183b) | 27.6 |
| each attention score computed once (40c1df9) | 29.1 |
| the router's picks sorted, the indexer's blocks selected in four rounds | **30.8** |

- **The third and fourth rewrites:** the router's picks ranked each of 512 experts
  against all the others (512 x 512 comparisons): sorted instead, 1.375 to 0.472 ms a
  token; the indexer's selection found its threshold in 31 rounds: in 4 now, 0.81 to
  0.57 ms at 10,000 positions. The same bits. On the real engine the layers up to their
  picks 12.57 to 11.58 ms; the session run **30.8 tok/s** (`C/session/lead-qwen-k3`).
- **The second pass, the CPU's side first
  (main 0402b8e):** this PC's RAM gives a plain read **62.5 to 63.2 GB/s** from two
  threads on, whatever the pattern, the number of threads or software prefetch (one
  thread 52; from the cache 540 to 640): an expert's 2.76 MB cannot take less than 44.0
  us, and the CPU's experts were within 10 to 15% of that (in a session a call cost 34 us
  and an expert 48.0, not the 71 and 48.6 of an earlier fit). So the CPU's side is at its
  floor. Two rewrites with the same bits (both models' CPU kernel: gpt-oss-20b's hash
  with every expert on the CPU holds): the experts' decode by a float lookup and the
  processor's fp16 (1.79 to 1.25 ns a block in the cache; from RAM an expert 44.3 to 45.0
  us of the 44.0 the bus allows), and three of the pool's workers looking for the next
  call before they sleep (a call 34 to 23 us). On the pinned code reply the experts that
  are there take 8.81 to 8.23 ms a token and a token 24.07 to 23.54 ms on the GPU's
  clock: 0.5 ms. In the scripted session the pair in one hour gave 29.2 and 30.5
  tok/s; one more run of the new build gave 29.2 on the same 1,302 tokens: **two
  session runs an hour apart differ by more than this gain**, so the clocks are its
  measure. Also seen there: a written token waits 4.4 ms for reads in a session (the
  rule that waits for a layer's heaviest missing pick), which is being measured next.
- **What a token that never waits still waits for: 5 ms of it in a session, and a rule
  that waits a third as often at the same distance from exact** (main 70f375e; `--wait-heaviest N --wait-share S`: of a layer's N heaviest wanted
  experts that memory lacks, those are waited for whose weight among the ten is at least
  S; the default is the rule as it was, to the bit). The table, one run a cell;
  against exact on 250 tokens after each of three prompts, the hot set pinned: the share
  of exact's most likely token, the KL, the ms of a token waited:

  | rule | code | prose | encyclopedia (2,743 tokens) |
  |---|---|---|---|
  | the heaviest, always (the default, `qwen`) | 97.2%, 1.82e-2, 1.09 | 93.6%, 2.71e-2, 1.59 | 95.2%, 1.73e-2, 2.27 |
  | none | 97.2%, 1.48e-2, 0.18 | 95.6%, 2.94e-2, 0.42 | 96.0%, 3.97e-2, 0.87 |
  | **the heaviest if its weight is at least 0.16 (`qwen-fast`)** | 96.4%, 1.35e-2, 0.89 | 93.6%, 2.29e-2, 0.99 | 94.8%, 1.86e-2, 1.18 |
  | any of the ten at least 0.25 | 97.2%, 1.24e-2, 0.58 | 95.6%, 2.71e-2, 0.42 | 94.8%, 2.59e-2, 0.97 |
  | any at least 0.16 | 97.6%, 1.20e-2, 1.14 | 95.2%, 2.08e-2, 1.40 | 94.8%, 1.91e-2, 1.55 |

  | the scripted session, never waiting | written, tok/s | ms of a token waited | the third request alone |
  |---|---|---|---|
  | the heaviest, always (two runs) | 29.7, 29.3 | 5.11, 4.92 | 25.8, 25.9 |
  | none (two runs) | 36.1, 37.5 | 0.70, 0.46 | 34.0, 32.9 |
  | the heaviest if at least 0.16 (two runs) | 35.7, 35.4 | 1.34, 1.59 | 33.6, 31.8 |
  | the heaviest if at least 0.16 (one more run) | 35.6 | | **33.0** |

  The KL of 249 tokens moves by a quarter from text to text under one rule; only waiting
  for none stands out (the encyclopedia). A session's replies differ from run to run (the
  hot set is not pinned), and long thinking replies write faster a token than calls, so
  **the third request, a reply of 335 to 384 tokens in every run, is the like-for-like
  row: 26 to 33 tok/s, a quarter faster.**

  **But the rules that wait less derail the scripted session more often, in every run
  there is** (the count): replies of a
  session's 8 that ran to their 384 tokens without a call:

  | rule | ms of a token waited | replies cut, by run |
  |---|---|---|
  | the heaviest, always (the default, `qwen`) | 4.9 to 5.1 | 0, 0, 1, 1, 1 |
  | any at least 0.12 | 6.5 | 1 |
  | any at least 0.20 | 3.3 | 0 |
  | any at least 0.16 | 2.2 | 3 |
  | the heaviest if at least 0.16 (`qwen-fast`) | 1.3 to 1.6 | 5, 3, and the run 5 |
  | any at least 0.25 | 1.2 | 4 |
  | none | 0.5 to 0.7 | 2, 6 |

  0 or 1 cut replies in all 7 runs of the rules that wait 3.3 ms or more; 2 to 6 in all 7
  runs of those that wait 2.2 ms or less. After a cut third reply the default wrote a
  call next in 3 of 3 runs; the fast rules wrote another 384 tokens of thinking in 6 of
  7. One script, the hot set not pinned, and the check against exact on given tokens did
  not show it; but this is the model writing freely, which that check is not, and it
  points one way in 14 of 14 runs. It also explains part of the session's speed under
  those rules (1,850 to 2,500 tokens of mostly thinking, which writes faster a token,
  against 1,050 to 1,300). **So the first reading, that the rule is as
  near to exact as the default, holds token for token and does not hold for what the
  model then does: `qwen-fast` stays a choice marked experimental, `qwen` the default,
  until tasks are answered under it.** "Any at least 0.20" is the one point in between
  that kept the script on course (0 cut, 3.3 ms waited, 30.4 tok/s, the third request
  29.7): one run.
  **A hand test settled it (2026-11-26, one session each on the same request):** under `qwen-fast` the model thought for about 7,200
  tokens, then called Edit on a file that did not exist with the old text equal to the new
  (an error), then wrote the whole file in one call that the reply's limit of 8,192 tokens
  cut. Under `qwen` it also thought long (a first reply of 8,192 tokens, all thinking, cut
  and asked again) and then built the file in parts through Bash over 18 requests. Judged
  by hand, the model did worse under the fast rule. One sample a mode, the same way as the 14
  runs above. `qwen-fast` is out of the launchers; the engine keeps the flags
  (`--wait-heaviest 1 --wait-share 0.16`). The task yardstick under three
  rules was dropped with it: the one rule that stayed on course gained 3% (inside a
  session's spread), and those that gain a fifth are those that derail.
- **The second pass on the GPU, its first two rewrites (main 54fe209):** a kernel of few
  workgroups whose threads wait for each word before they ask for the next pays the
  memory's latency a step; asking several steps ahead gives the same words into the same
  sums (the same bits). The two narrow 324-row products 20.1 and 17.9 us a matrix to 9.4
  and 9.6; the two write-backs 0.37 ms a token each to 0.17 and 0.20. On the real engine
  (the code reply, 200 tokens never waiting, pinned, the builds in turn twice): **the
  layers up to their picks 11.09 and 11.08 ms to 10.07 and 10.06**, a token on the GPU's
  clock 23.95 and 24.21 to 23.32 and 23.00 ms, written 37.7 to 38.9 tok/s on average. The
  part up to the picks is serial with everything (the CPU cannot start a layer's experts
  before its picks are out), so this millisecond is a millisecond off every written
  token, never waiting or exact (the first note said otherwise and it took that
  back). The check: both hashes, 63 tests, and the benchmark's step at 10,065
  positions 11.87 to 10.98 ms. Tried with them and left out: the same in the delta rule
  (no gain, and the bits moved), in the bf16 products, a layer's two passes as one.
- **Found by the kernel study, built in the forward pass (main 77d4b7f):** the
  second position of a short run cost 7 to 8 ms because any run of more than one
  position went to the batch's product kernel (8 rows and 8 positions a workgroup: for 2
  positions it computes 8, on an eighth of the workgroups). With a kernel of one row and
  eight positions for runs of 2 to 8: runs of 2 take 20.8 and 16.4 ms on the engine
  (GPU and hand-offs), runs of 4 take 22.8 and 18.8; a short run still gives a step's
  bits. Every pass of the head pays this.

## Tasks answered by the big model (a small check)

Five tasks at each of three efforts through `engine serve`, exact, temperature 0, the
prompts llama.cpp's server would send (`servecheck`: 15 of 15); the runs are in
`results/qwen-quality.md`. The same five tasks the control answered at effort low.

| 5 tasks | solved | tokens written | seconds a task |
|---|---|---|---|
| Qwen3.8-Flash-Next on our engine, exact, low | 5 | 2,983 | 34.4 |
| exact, medium | 5 | 3,826 | 40.9 |
| exact, high | 5 | 2,849 | 35.5 |
| never waiting, low | 5 | 2,953 | 24.8 |
| never waiting, medium | 5 | 3,922 | 30.7 |
| never waiting, high | 5 | 2,955 | 25.3 |
| the control on llama.cpp, low (stored) | 5 | 2,957 | 19.5 |

- **All thirty right, and never waiting gave the final answer exact gave in all fifteen**
  (fourteen of its replies differ in their text). The stored replies, scored
  again: the same. Its seconds leave out the 4 to 5 s the yardstick spends putting RAM
  and VRAM back before a request, which a chat never pays.
- Never waiting takes 25 to 29% less time for the same answers: replies at 25 to 30 tok/s
  against 15 to 23, no shorter.
- The two models write as many tokens for these tasks, and the control writes them at 31
  tok/s: at equal seconds the big model does not win here (25 s a task at best against
  19.5). These tasks do not separate the two models' answers at all.
- Effort makes little difference on these tasks (on a code question `engine chat` wrote
  73 tokens at low against 395 at Claude Code's own effort).
- One run of each mode; never waiting's replies are one sample each.

## The head that proposes further tokens: researched, not in the engine

`docs/qwen4-mtp.md` says what it is (a 49th layer beside the model, 2.2 GB, that drafts
the next tokens; the main model checks them in one batch) and how it was measured. On
llama.cpp b12675, temperature 0, thinking off, three drafts a pass, one rig job each:

```
PY=$PYCPU bash lab/qwen4-mtp.sh NAME prose,code 48 mtp 3          (and: ... 48 none)
PY=$PYCPU bash lab/archive/qwen27-mtp.sh NAME prose,code,tool 128 mtp 3   (and: ... 128 none)
```

| llama.cpp | tokens a pass | tok/s without | tok/s with the head |
|---|---|---|---|
| big model, prose | 2.42 | 3.97, 4.16 | 3.80, 3.80 |
| big model, code | 3.62 | 4.08, 4.51 | 7.06, 7.14 |
| big model, a tool call | 3.71 | 4.62 | 4.56 |
| control, prose | 2.12 | 31.1 | 38.1 |
| control, code | 3.50 | 31.0 | 61.6 |

The repeats: the control's two rows (in the control's section above: 37.9 and
61.7, 2.12 and 3.50 tokens a pass); the big model on code, 34 of 37 drafts accepted and
48 tokens in 14 passes (3.4 a pass; 5.5 tok/s, the page cache cold; the tool call's
prompt did not fit in the same job); and the experts a checking batch reads, counted on
another text: 2, 3 and 4 consecutive positions pick 1.64, 2.19 and 2.70 times one
position's experts (three other texts: 1.65, 2.19, 2.69).

- Code and tool calls are drafted well (the lab's reference of the head on our exact
  model: 100%, 96% and 91% of first, second and third drafts accepted on code; 77%, 60%
  and 70% on prose, from 94 positions).
- In our engine a pass that checks three drafts reads the fixed weights once and 2.7
  times the experts. What that gives with each mode is worked out in `docs/qwen4-mtp.md`
  (its arithmetic of a pass, by mode): arithmetic, not measured.
- It needs, before it can run: batches that return the logits and the last layer's
  residual at every position, the recurrent state kept after each of a batch's last
  positions, and about 0.5 GB of VRAM.
- **What the server's sampling leaves of it** (2026-11-26; the server counts it
  for every request since): a greedy draft can be accepted only where the main model's
  draw is its most likely token. In the scripted session at the server's sampling
  (temperature 1, top_p 0.95, top_k 20, as Claude Code leaves it; never waiting; 1,713
  tokens) that is 791 of 797 tokens of calls (99.2%) and 760 of 916 of thinking (83.0%):

  ```
  KEYHOLE_SAMPLE=1 KEYHOLE_TURNS=1 bash lab/session.sh qwen session C/session/lead-qwen-sampled
  ```

  A real session (15,349 tokens written at 23.9 tok/s, 94% of the engine's time
  writing, no prompt read again) is why the head is next after a step's moves: calls are
  half of what such a session writes, and a pass of several positions shares the parts of
  a token that nothing else shrinks.
- **Drafts copied from the context instead** (`python -I lab/qlookup.py C`, a replay on the
  recorded sessions): 1.46 to 1.54 tokens a pass alone (calls 1.9 to 2.2, thinking 1.24):
  no substitute for the head.

**Built: the head in the engine, writing in `run`** (main 9dbe823
and e9254d2, 2026-11-26; off unless `--head FILE`; the server and the chat not wired yet).

```
$E mtp MFLASH C/qwen-engine/warm-wiki-300.bin MTP C/qwen-mtp/mtp-check-code.bin --vram-gb 0 --ram-gb 3        # the head against the lab
$E verify MFLASH C/qwen-engine/warm-wiki-300.bin C/model-check-qwen.bin --vram-gb 6 --still [--steps 46 --batch 8 --head MTP]
$E run MFLASH WARMQ C/qwen-engine/code.bin --tokens 250 --ctx 32768 --ram-gb 24 --no-wait 0 [--head MTP]
```

- **The head is the lab's:** on both check files every draft, every list of ten tokens in
  order and every pick of its experts is the reference's, three draft steps a chain (91
  chains of code, 82 of prose; the run of the code file: 91 of 91 in each step).
- **Taking back is exact:** the check file written token by token with the head (18
  passes, 30 drafts, 28 kept, 2 taken back) hashes to e6869d51beb3449c, as without the
  head at the same pin; `run --save` head off and on gives the same
  bytes, tokens and logits (code and prose, exact and still).

| 250 tokens written | without | with the head, 3 drafts | tokens a pass |
|---|---|---|---|
| exact, still, 1,627 experts pinned: code | 18.39 tok/s | 26.53 | 3.01 |
| the same: prose | 18.15 | 22.46 | 1.84 |
| never waiting: code (two runs each) | 37.1, 38.3 | 45.0, 49.0 | 3.57, 3.29 |
| never waiting: code (one more run each) | 37.51 | **45.24** | 3.57 (180 of 205 drafts kept) |

- **Less than computed, and why** (the arithmetic said 56 to 60 ms for a pass of
  four positions; it takes 79.5 ms for 3.63 tokens). The GPU's side is as computed: 17.3
  ms up to the picks, 5.7 of drafting (a draft step 1.01 ms on the GPU's clock, 1.9 with
  the read-back of its logits). **The CPU's experts are 35.4 ms of the pass and the GPU
  waits for them:** the head, its cache and the copies of the recurrent state take 880
  (847 at the load when measured again: `docs/qwen4-mtp.md`, section 14)
  experts' room of the hot set (2,651 experts to 1,767; VRAM serves 57 to 60% of the
  picks for 69 to 70%); a pass's positions share fewer of the CPU's experts than the
  document took (0.80 of their bytes at four positions, not 0.70); a pass moves 8 experts
  into VRAM where its tokens moved 8 each. The CPU's part per position does not fall
  with a pass's length (8.9, 8.7, 8.5 ms at 4, 6, 8 positions), so 5 and 7 drafts gain
  nothing on code (45.3 and 42.5 tok/s).
- So the head's worth now hangs on the CPU's experts and on VRAM's share: the kernel
  study measures the first (what this PC's RAM can deliver; 48.6 us an expert is
  57 GB/s), the forward pass the second (moves by the tokens kept; the head's room
  in VRAM), with the scripted session as the judge.

**The head in a session: wired into the server and the chat, on by default since 2026-11-30 (the last point below)** (main
3d12f6f and after; `serve`, `chat`, `run` and `verify` take `--head FILE [--draft K]
[--sure P]`). The runs of the scripted session, one each, the head off and on in
turn on the same build (`[KEYHOLE_SAMPLE=1] KEYHOLE_TURNS=1 bash lab/session.sh qwen
session OUT ENGINE [--head MTP]`, `qwen-exact short` for exact):

| the scripted session | written, tok/s: off, on | reading, s: off, on | tokens a pass: all, thinking, answers, calls | drafts kept | VRAM's share of the written picks: off, on |
|---|---|---|---|---|---|
| never waiting, temperature 0 | 29.2, 32.0 | 43.3, 47.8 | 3.46: 3.27, 4.00, 3.83 | 86% | 50.1%, 38.5% |
| **never waiting, the server's sampling (as the launchers run it)** | **30.3, 29.9** | 41.7, 45.1 | 3.14: 2.74, 3.86, 3.80 | 80% | 52.1%, 39.6% |
| exact, the first five requests | 18.6, 22.6 | 37.0, 39.8 | 3.10: 2.72, none, 3.86 | 95% | 41.8%, 30.7% |

- **Where the launchers run, the head gains nothing yet.** A pass's time is the CPU's
  experts, and beside the head VRAM serves 38 to 40% of the written picks, not 50 to 52%:
  a session's pass of four positions spends about 50 ms in the CPU's experts and about
  100 ms in all for 3.4 tokens. Of the 12 points lost, about 5 were the moves (8 a pass
  where its tokens moved 8 each: since mended, VRAM's share 38.5 to 44.0% and the speed
  the same, 32.0 and 32.3 tok/s, the moves being made with the GPU idle) and about 7 are
  the 886 experts of room the head takes. With sampling the drafts die in thinking (the
  draw is the most likely token at 82% of its tokens) and a refused position costs what
  a kept one costs.
- **Exact gains 22%** at temperature 0 (18.6 to 22.6 tok/s).
- **At the server's sampling** (2026-11-27, main 1b7674e; `docs/qwen4-mtp.md` section 14, with
  the commands): exact mode gains 6% in the same session's first five requests (17.0 to 18.1
  tok/s, 95% of drafts kept) and 10% and 3% on the code and prose replies (the same 250 tokens
  with and without the head at one seed); never waiting, the session lost 23% with the head
  (31.9 to 24.6 tok/s, 72% of drafts kept) and the code reply 3% and 20% in two pairs of runs.
  There a pass of four positions costs 3.7 steps: the CPU's experts and the waits for reads, 59
  of its 96 ms, are paid again for every position, and the head's room is about 8 ms of it. So
  the reading above, that the room is most of what the head costs in this mode, does not hold; a
  lighter head would not close the gap, and none was built.
- Past 2,050 positions the text with the head is the text without it (the 2,743-token
  prompt, then 120 tokens, exact and still: the same bytes; 16.3 to 22.3 tok/s).
- The checks of the wiring: 63 tests, the step's hash, `servecheck` 27 of 27, and
  Claude Code end to end on gpt-oss-20b (through the same loop) and on Qwen never waiting
  with the head off and on.
- **Never waiting takes the head since 2026-11-30.** The checking run in two halves (main
  afdba9e: the GPU on one half while the CPU computes the other's experts; the code reply 56.4
  and 56.9 tok/s against 60.8 and 66.2) and the moves packed beside the draft steps (91af0f5)
  turned the loss into a gain: the code reply 60.3 to 61.3 tok/s with the head against 50.6 to
  50.9 without it (`run`, 250 tokens, 2026-11-30). Two Claude Code sessions on this PC, with
  different work: 42.0 tok/s without the head (51 requests, 62,052 tokens, 5.2% of the picks
  stood in for) and 46.9 with it (17 requests, 3.12 tokens a pass, 78% of the drafts kept, 5.9%
  stood in for). So `chat.sh` gives `qwen` the head where its file is; `KEYHOLE_HEAD=0`, or the
  app's switch, gives its 2.2 GB of VRAM back to experts.

## The moves on the copy engine: about 3% with the head

A pass's moves, some 26 experts out of VRAM and 26 in (144 MB), were copied on wgpu's one queue
once packed, and the draft steps after them waited until they were done. The card has a queue
family that only copies (AMD's DMA engine). The engine now gives it the copies out of VRAM at the
planning, and the copies into VRAM in chunks of 7 moves, each as soon as the packer has packed it.
The checking run waits for the engine's fence, and a barrier, before it reads the slots. The
buffers the copies touch are made for both queue families (`engine/src/gpu.rs`, `Dma`;
`engine/src/qwen4/moves.rs`, `moves_dma`). `KEYHOLE_DMA=0` puts the copies back on wgpu's queue.
With it came the chained draft steps: a draft step's ten most likely found on the GPU and waited
for by an event (`KEYHOLE_HEAD_TOP=0` or `=map` for the old ways).

```
KEYHOLE_TIMES=1 [KEYHOLE_DMA=0] $E run $MFLASH $WARMQ C/qwen-engine/code.bin --tokens 250 --ctx 32768 --ram-gb 24 --no-wait 0 --head MTP
[KEYHOLE_DMA=0] $E run $MFLASH $WARMQ $F/qwen-ref-code-tokens.bin --tokens 200 --ctx 32768 --ram-gb 24 --vram-gb 6 --head MTP --save RUN.bin
```

- **Exact.** With the hot set pinned (`--vram-gb 6`; at 9 with the head the engine says the pin
  does not hold, and two runs then differ in their last bits), the saved logits are the same bits
  at 200 of 200 positions with the copy engine and without it, 396 experts moved into VRAM in
  both. The gates print what they printed: `17824bbef4fa73ec` (experts moving),
  `44fb1d4e934ae8fc` (going back, with the head); the unit tests, 151 passed.
- **Faster by about 3%.** The code reply with the head, never waiting, in five alternating pairs
  (2026-12-01): 55.99, 54.48, 55.55, 56.04, 54.53 tok/s with it against 54.11, 52.58, 54.55, 53.40,
  53.38 without, 55.3 against 53.6 on average. A pass of four positions takes 64.6 ms against 66.9.
  Drafting fell from 8.1 to 8.5 ms a pass to 6.6, the steps after the first no longer waiting
  behind the copies (3.4 ms of waiting became 1.3). The checking run now waits 1.5 to 1.6 ms for
  the copy engine instead.
- **What limits it.** Beside the draft steps' kernels the engine copies at about 21 GB/s, so a
  pass's copies take it about 6.7 ms. Its copies into and out of RAM slow the packing that shares
  RAM with them, which gave its last chunk 4.4 ms after the planning instead of 3.1. All of a
  pass's moves move some 290 MB through RAM: packing, both directions of copies.
- **Not measured.** A Claude Code session with it. These pairs ran while the CPU's experts took
  27.2 ms of a pass of four. In a sitting earlier that day they took 24.4 ms, and there a first
  version, which gave all the copies into VRAM at once after the packing, tied (59.8 and 59.8 tok/s
  against 61.1 and 59.9; the checking run waited 2.3 ms). The chunked version was not run in that
  state.
- **Taken out.** A second lane: the copies out of VRAM on a compute queue beside the copy engine,
  in chunks, each chunk's copies in waiting for its own copies out by a semaphore. The checking
  run's wait fell to 0.4 ms, but the draft steps slowed from 6.6 to 8.1 ms, as the compute queue's
  copies run on the units the steps run on: 52.7 and 52.6 tok/s against 54.1 and 55.8 with the
  copy engine alone (`docs/negative-results.md`).

## The moves packed straight into VRAM: about 3% more with the head

The card lets the CPU write its memory (Resizable BAR: a memory type in VRAM that the CPU maps,
15.98 GiB of it on this card). The buffers of the experts VRAM holds are now made of it
(`engine/src/gpu.rs`, `vram_mapped`), and the packer splits each expert that comes into VRAM
straight into its slot over PCIe, instead of into RAM for the copy engine to copy. The copy engine
copies only the experts that leave, in the same chunks of 7 moves, each chunk with its own fence:
the packer waits for a chunk's copies out before it packs the chunk's experts over them. After the
packer, a barrier makes its writes visible to the checking run (`engine/src/qwen4/moves.rs`,
`moves_dma`; `engine/src/qwen4/draft.rs`). `KEYHOLE_BAR=0` copies the experts in on the copy engine
as before, and so does the engine where the card has no such memory or the rows' block is lent
(`KEYHOLE_LEND`).

```
KEYHOLE_TIMES=1 [KEYHOLE_BAR=0] $E run $MFLASH $WARMQ C/qwen-engine/code.bin --tokens 250 --ctx 32768 --ram-gb 24 --no-wait 0 --head MTP
[KEYHOLE_BAR=0] $E run $MFLASH $WARMQ $F/qwen-ref-code-tokens.bin --tokens 200 --ctx 32768 --ram-gb 24 --vram-gb 6 --head MTP --save RUN.bin
kbench bar [MOVES] [ROUNDS]
```

- **Exact.** With the hot set pinned, the saved logits are the same bits at 200 of 200 positions
  with it and without it, 396 experts moved into VRAM in both. The gates print what they printed:
  `f6619eb5c28cdb77` (nothing moving), `17824bbef4fa73ec` (experts moving), `44fb1d4e934ae8fc`
  (going back at `--vram-gb 5`, with the head and without); the unit tests, 151 passed.
- **Faster by about 3%.** The code reply with the head, never waiting, in five alternating pairs
  (2026-12-02): 63.76, 62.42, 61.22, 63.93, 64.00 tok/s with it against 59.02, 61.01, 62.20, 59.66,
  62.45 without, 63.1 against 60.9 on average (+3.6%). In this mode what arrives in time differs
  from run to run, and so do the tokens a pass (3.16 to 3.38 both ways); the time of a pass of four
  positions depends on that less: 52.3 ms against 53.7 (51.9 to 52.9 against 53.3 to 54.1). The
  checking run no longer waits for the copy engine (0.00 ms a pass against 0.96 to 1.16), the draft
  steps' wait for the packer fell from 1.43 to 1.55 ms to 0.75 to 0.86, and drafting from 6.65 ms a
  pass to 6.32 on average.
- **Half the moves' traffic through RAM.** A pass's moves read and wrote some 290 MB of RAM: the
  store's 72 MB read by the packing, 72 MB packed into RAM, the same read again by the copy engine,
  and 72 MB copied out of VRAM. Packed into VRAM, the store's read and the copies out are left,
  about 145 MB.
- **The parts alone** (`kbench bar`: 26 moves, 71.9 MB each way, the median of 9 rounds):
  - A kernel reads the VRAM the CPU maps as fast as the rest: 1 GB at 539 GB/s against 540.
  - Packing alone at 15 threads takes 2.71 ms into RAM (26.5 GB/s) and 3.43 ms into VRAM (21.0
    GB/s); at 4 threads both take about 4.0 ms (18 GB/s).
  - The copy engine alone takes 2.6 ms each way (27.5 GB/s).
  - A whole pass, packed and every copy done: 5.1 to 5.6 ms both ways on an idle card. Beside 3 GB
    of copies from VRAM to VRAM on wgpu's queue, which stand in for the kernels' traffic, 5.2 to
    5.9 ms packed into VRAM against 6.9 ms with the copies in on the copy engine.
  - Read back, the experts are the same bytes every way.
- **What it costs.** Making the shared buffers at load takes 1.2 to 1.8 s with mapped memory (2 or
  3 tries) against 0.4 to 0.9 s without (2 to 4 tries).
- **A load that failed, fixed with it.** With the copy engine on (since the copies moved there), a
  load could stop with "VRAM for the experts and the keys". A load's first try sizes the experts
  past what VRAM holds, and is meant to try again with less once it sees VRAM past its budget. The
  buffers the copy engine needs are on memory of their own, and the driver refuses such memory
  where VRAM has no room (here at 15.48 of 15.53 GB) instead of making it past the budget, as it
  does wgpu's buffers. A refused buffer now counts as past the budget: the load frees what it made
  and tries again with less.
- **Lost.** Packing into VRAM with streaming stores, which skip the CPU's caches: 3.94 ms at 15
  threads (18.2 GB/s) against 3.43 with plain stores (`docs/negative-results.md`).
- **Not measured.** A Claude Code session with it; the prose reply.

## Images: researched; the encoder is in the engine, not yet joined

`docs/qwen4-vision.md` says how a picture becomes rows the text model reads, and
`lab/qwen4_vision.py` is the lab's reference of it. Against llama.cpp b12675, in rig jobs
(outputs in `C/qwen-vision/`):

```
PY=$PYCPU bash lab/qwen4-vision-check.sh C/qwen-vision
```

| The big model, our image rows against llama.cpp's own run | |
|---|---|
| a picture of a sentence (64 of the prompt's 93 tokens) | llama.cpp's most likely token at 14 of 14 steps, KL mean 1.3e-3; its CPU run against its Vulkan run: 14 of 14, KL mean 3.0e-2 |
| a picture of three shapes | 19 of 20; the one flip is a near tie on both sides |
| image rows themselves, five pictures | 1.2e-2 to 5.7e-2 off llama.cpp's, as far as its CPU and Vulkan runs are from each other; a deliberate bug lands 15 to 100 times farther |

The two comparisons of tokens, repeated (`lab/qwen4_vision.py probs`: 14 of 14
with KL mean 1.34e-3, and 19 of 20) and checked that the change this made to
`lab/qwen4.py` (three rotary positions a token) leaves text as it was: layers 3, 4 and 47
of the stored prose pass and layers 3 and 7 of the pass with the indexer on come out the
same to the bit.

- A 1920 x 1080 screenshot is 2,040 tokens of context. llama.cpp's encoder takes 1.03 s
  for it on the GPU; reading 2,040 prompt tokens is what costs: 136 s at the engine's 15
  tok/s of today. One screenshot and a question already pass the 2,050 positions where
  the indexer begins.
- The encoder's file is 617 MB: the room of 223 experts if it stayed in VRAM, or 32 ms a
  picture if it is sent block by block when needed.
- The model's own processor allows 16,384 tokens a picture (a 12 MP photo: 11,844);
  llama.cpp caps at 4,096. The server will need a cap.
- Not checked: video, several pictures in a prompt, a picture in a tool result, JPEG,
  image prompts past 2,050 positions.

**The encoder in the engine** (`engine/src/qwen4_vision.rs`; the
repeats, one rig job): a picture file to the text model's rows on the
GPU, not yet joined to the text model.

```
$E vision MMPROJ C/qwen-vision/images/ocr.png OUT.bin --against C/qwen-vision/embd/ocr-ours.npy C/qwen-vision/embd/ocr-llama-gpu.npy
$E vision MMPROJ C/qwen-vision/images/screen.png OUT.bin --runs 3 --against C/qwen-vision/embd/screen-ours.npy
```

| picture (tokens) | the engine's rows against the lab's | against llama.cpp's | GPU time | VRAM at its peak |
|---|---|---|---|---|
| a sentence (64) | 7.8e-6, worst token's cosine 1.000000 | 1.5e-2 | 0.09 s | 177 MB |
| a page (240) | 1.1e-5 | 4.4e-2 | 0.18 s | 244 MB |
| a 1920 x 1080 screenshot (2,040) | 2.8e-5 | | 2.24 s (llama.cpp: 1.03 s) | 687 MB |

Two f32 implementations of the encoder agree to 1e-5, where llama.cpp's two backends are
1e-2 to 6e-2 apart; the lab's rows with a deliberate bug are 0.98 away by the same
measure. The picture is decoded by Windows' own decoder (PNG and JPEG checked; a picture
of more than 100 megapixels is refused). Left: the attention of the encoder is one query a
thread (half of the screenshot's time), and the join: image rows in place of token
embeddings, three rotary positions a token, the model's GPU device shared.

## The context goes back: checkpoints of the recurrent state

2026-11-26 (`Qwen4::keep`, `rewind`, `engine back`; not yet
run again). Until now a prompt that differed from the context anywhere before its end
was read again from its first token: the linear-attention layers' state sums up every
position before, and one copy was kept.

**What it cost** (the server's logs of four real sessions, 62 requests answered;
counts and seconds only): five prompts left the context. Read again from zero: 5,429 tokens
in 49.1 s, 11,999 in 108.4 s, 1,317 in 14.6 s, 1,378 in 14.6 s, and 27,874 tokens of which
20,480 were read in 162 s before the session ended. Where they differed, against the end of
the prompt before (where the reply began): three inside that reply (+332, +390, and +4,095,
the last token of a reply cut off by its limit), one 7 tokens before it (a reminder
appended to the user's message), one at token 9 (the effort changed: nothing can be kept).

**What a sequence carries beside what is filed by position** (docs/qwen4exp.md section 11;
`engine back` prints the total):

| what | where it lives | bytes |
|---|---|---|
| S of the 36 linear-attention layers, 48 matrices of 128 x 128 each | VRAM | 113,246,208 |
| their convolution windows, 3 positions of 10,240 channels | VRAM | 4,423,680 |
| the n-gram layer's history, c of 9 positions | VRAM | 368,640 |
| with the head: its residual of the position before, 4 x 2,560 | VRAM | 40,960 |
| the n-gram layer's two tokens, the position, the ring's copy | the CPU | a few words |
| **a checkpoint** | RAM the GPU copies into (`Gpu::host`) | **118,038,528** (with the head 118,079,488): 42.7 experts' worth |

Filed by position, and so in no checkpoint: the attention's keys and values, the indexer's
raw keys and block keys (a block's is made when its last position is run), the head's
cache. A position run again writes its own before anything reads them. What only steers
where experts are (uses, what written tokens used, RAM's ages) stays as it is.

**What a copy costs** (`engine back`, each waited for; the engine itself waits for neither):
4.7 to 4.8 ms to keep a checkpoint, 4.3 to 4.5 ms to go back to one, 0 bytes more of VRAM
in use. The first time a checkpoint's memory is allocated it takes 17 to 88 ms in all (eight
times a process at most; the memory is then used again). A copy takes 43 experts' room in
VRAM and 4.7 ms to bring to RAM: none is kept in VRAM.

**Where they are.** One where every batch ends: that is where a reply starts, and, as the
server reads a prompt a call a piece, every 1,024 positions of a long prompt. One behind a
written token once 1,024 positions have passed since the last. At most eight, 0.94 GB of
RAM, 342 experts' worth: if that came out of the experts' 24 GB it would be 4% of what RAM
holds, about 1.6% of the speed by the measurement of 20 against 24 GB above; taken from the
7 GB left beside them it costs no speed. With one too many, the one leaves whose leaving
opens the smallest gap for how far back it lies (`leaves`). The rule replayed on the counts
of a real session (S4 in `results/client.md`) up to its 27,824 tokens (`cargo test`,
`checkpoints_stand_close_near_the_end`; the simulator says, no rig):

| checkpoints kept, of 8 | 10,342, 16,390, 18,438, 21,925, 24,384, 25,408, 26,432, 27,257 |
|---|---|
| a prompt that differs N tokens before the end reads, beyond those N | 100: +467; 300: +267; 600: +792; 1,500: +916; 3,000: +440; 6,000: +3,386; 12,000: +5,482; 20,000: +7,824 |
| the same with an even spacing instead | 600: +3,864; 1,500: +2,964; 3,000: +1,464; 6,000: +1,659; 12,000: +2,507 |
| with 16 checkpoints, 1.9 GB | at most +1,027 at any of those N |

The five prompts above would have read 1,086, 609, 293, 1,378 and 617 tokens: about 40 s
in place of about 400 (computed from the rule and the reading speeds below, not run).

**Exactness** (`engine back`: a prompt and a reply, then the same prompt with another
token at D read from the latest checkpoint at or before D, then the same from zero, the
same tokens written both times; exact, `--still`, the hot set pinned):

```
$E back MFLASH C/qwen-engine/warm-wiki-300.bin C/qwen-ref/code-tokens.bin --vram-gb 9 --still --batch 4 --tokens 8 --at 40        # the gate, 25 s
$E back MFLASH C/qwen-engine/warm-wiki-300.bin C/qwen-engine/code.bin --vram-gb 7 --still --batch 256 --tokens 8 --at 1200
$E back MFLASH WARMQ C/qwen-engine/wiki-tokens.bin --vram-gb 6.5 --ram-gb 24 --still --tokens 16 --at 2600 [--long 4096 | --scratch-from 100000]
```

| prompt, tokens | read in pieces | differs at, back to | read after going back | the same from zero | the reply's logits, against from zero |
|---|---|---|---|---|---|
| code, 55 | of 4 (as steps) | 40, 40 | 15 in 0.64 s | 55 in 1.65 s | **the same bits**, 9 of 9 rows: `2ccb92608d152a86` (the gate) |
| the same, `--batch 3 --top-k 8`: the indexer choosing, a checkpoint inside a block of four | of 3 | 40, 36 | 19 in 0.69 s | 55 in 1.28 s | the same bits, 9 of 9 |
| the same at `--vram-gb 5`, without the head and with `--head MTP` (passes, drafts taken back) | of 4 | 40, 40 | 15 in 0.6 s | 55 in 1.6 s | the same bits, 9 of 9, and one hash both ways: `44fb1d4e934ae8fc` |
| code, 1,354 | of 256 | 1,200, 1,024 | 330 in 5.48 s | 1,354 in 20.33 s | the same bits, 9 of 9 |
| encyclopedia, 2,743 | of 1,024, the old way (`--long 4096`) | 2,600, 2,048 | 695 in 7.36 s | 2,743 in 24.38 s | the same bits, 17 of 17 |
| the same | of 1,024, by expert without the scratch (`--scratch-from 100000`) | 2,600, 2,048 | 695 in 7.75 s | 2,743 in 24.25 s | the same bits, 17 of 17; all 33,360 picks |
| the same, as the server reads it | of 1,024, by expert with the scratch | 1,500, 1,024 | 1,719 in 12.43 s | 2,743 in 18.59 s | other bits; all 82,512 picks the same; KL 1.6e-9, at most 9.4e-9 |
| the same | the same | 2,600, 2,048 | **695 in 5.22 s** | **2,743 in 18.51 s** | other bits; 711 of 33,360 picks differ, the first at position 2,073; KL 4.7e-5, at most 3.2e-4; the same most likely token at 17 of 17 |

- **Going back is exact.** Wherever a read repeats to the bit, the reply after going back
  has the bits of the reply from zero: pieces under 512 positions, the old way at any
  length, pieces by expert without the scratch; with the head; with the indexer choosing
  past 2,050 positions; with a checkpoint inside a block of four.
- **A piece that goes through the scratch does not repeat to the bit, with or without
  going back**, and the last row is that, not the checkpoint. Its sums are added in an
  order that follows what RAM holds (`long_experts`). The command's control, which no
  checkpoint has a part in: the first read and the last, both from zero, on the 2,600
  tokens the two prompts share, differ in 743 of 124,800 picks, **the first at position
  1,845, layer 21**: the tie of one part in a million recorded above for this text. The
  read after going back continues the first read's context, as it must; the read from zero
  took the tie the other way, and from there the two are two courses of the same model
  (2% of picks). Where the prompt changes before the tie (the row above it) no pick parts.
  Two reads from zero with RAM alike (`--at 500`, which finds no checkpoint to go back
  to): other bits, KL 2.2e-13.
- **With `--still` off** (the 1,354-token row, experts moving as they do in a server): the
  bits follow where the experts are, as between any two exact runs, and the picks are the
  same: all 15,840 of the positions read again, KL 1.1e-12 (at most 5.8e-12), the same
  most likely token at 17 of 17; 330 tokens in 6.21 s where from zero it is 23.75 s.

**Never waiting, what "the same" means.** What is kept of a context was never a fresh
read's in this mode: the model's own tokens were computed with stand-ins and are kept as
they were computed. Going back keeps that contract and no other: the positions before the
checkpoint are what the context held, to the bit; the tokens read again are routed
exactly, as every prompt is; what is then written depends on what VRAM and RAM hold by
then. Checked on the gate's command with `--no-wait 0`, twice: the row the prompt gives has
the bits of the read from zero and all 720 picks are the same; the eight written rows
differ from the reply after a read from zero by a KL of 4.4e-3 (at most 1.8e-2, the same
most likely token at 9 of 9), inside the mode's own distance from exact (2 to 3e-2); and
both runs hash to `9f82120fea1ac87e`: the same calls give the same bits, going back
included.

**Before and after, through the server** (`lab/session.py back`: Claude Code's system
prompt and tools and a pasted file, 3,309 tokens; a second question; then the second reply
sent back with a word put into its middle; then that request once more, as a client's
retry; the launchers' mode; one run of each executable, main's as it was built at 10:30):

```
WHO=name bash lab/session.sh qwen back OUT [MAIN/engine/target/release/keyhole-engine.exe]
```

| request | the prompt differs | main: kept, read | this build: kept, read |
|---|---|---|---|
| 1: the first prompt, 3,309 tokens | | 0, 3,309 in 30.03 s | 0, 3,309 in 28.75 s |
| 2: a turn that continues the context | | 3,333, 29 in 1.32 s | 3,333, 29 in 1.50 s |
| 3: the reply sent back changed, 3,409 tokens | at 3,372 of 3,386 held, 10 tokens into the reply | 0, 3,409 in **31.61 s** | 3,362, 47 in **0.97 s** |
| 4: the same request again | at 3,408 of 3,410, its last token | 0, 3,409 in **31.58 s** | 3,362, 47 in **0.53 s** |

The server needed no new code: it already asked `rewind` where to read on from, and "kept"
in its line of record is where the engine went back to. Request 4 shows the one place a
checkpoint sits a little wrong: the server runs a prompt's last token again for its
logits, so the checkpoint at the prompt's end is one token too late for a retry, and the
engine goes back to the one before (here the reply before, 47 tokens; in a session at most
a piece of the prompt, 1,024). The same holds for a prompt that differs in the last few
tokens of the prompt before (one of the five above: 293 tokens read where 60 would do). A
checkpoint a few tokens before the prompt's end would serve both; the server would have
to cut the prompt there itself, which was left alone.

On gpt-oss the server keeps the common start of any prompt as before (its windows are
kept every 1,024 positions): "849 prompt tokens, 803 kept" in a run of the same day.

**Not run:** a session of Claude Code itself at 27,000 tokens (the numbers for it above
are replayed counts); a user interrupting a reply and typing on (the server sees the
client gone; what the client then sends decides where the prompt differs, and the
checkpoint where the reply began is there for it); going back after a step or batch that
failed half way; a context of 49,152. **What it does not cure:** a prompt that differs in
its first tokens (the system prompt changed: one of the five), and a second conversation
between two requests of the first, which overwrites the positions the first one filed.
The control was not run (it was paused).

### The going-back gate's rare failure

2026-12-08, on main `95a7877` (after the fifth round). The gate printed "the same bits at 0 of
9 rows" once in 23 runs of `da90ee6`, the first run of a job after a run of Qwen4-35B-A3B's
4-bit-experts file. `engine back ... --trials N` now repeats the whole check N times in one
load, each trial held against the first, and says for a trial that parts which read parted,
at which position and layer, whether the GPU's hand-over (h′ and picks) or the CPU's sum
differed first, and whether the GPU's copy of the layer before's sum after its join was the sum
the CPU wrote; the gate's own output now also prints the hashes of the first prompt's reply and
of the read from zero beside the one after going back. The gate's command with `--trials N`:

| circumstance | processes | trials | as the first |
|---|---|---|---|
| alone, 5 of them a copy of the executable never run before (a load of 21 to 23 s for 16), 4 the first run after the 4-bit-experts file | 10 | 64 | 64 |
| 12 busy loops on the 16 threads of the CPU, the build as main has it | 7 | 113 | 107 |
| the same, `KEYHOLE_ONE_PASS=0` / `KEYHOLE_JOIN=0` / `KEYHOLE_WARM=0` / `KEYHOLE_FETCH=0` | 1 each | 18 / 18 / 17 / 18 | all / all / all / 17 |
| the same, the build before the fifth round (`13057a4`) / at `--vram-gb 5` | 1 each | 17 / 14 | all / all |

Every load had 3,255 experts in VRAM (1,808 at `--vram-gb 5`), none "NOT pinned". In the 7 trials
that parted, the first difference was always the GPU's hand-over at some layer of some position
(layers 17, 21, 23, 32, 35, 37, in runs of four and in written steps, recurrent and attention
layers alike), with every CPU sum before it the same: the GPU's part of a layer started from
something else. In the one such trial run with the GPU's copy recorded, the GPU had position 57's
sum of layer 34 after the join other than the CPU wrote it, there and nowhere else in the
trial, and the next layer parted. Two of the seven parted in the first read, one of them before
the checkpoint that the read after going back continues: the failure of record. The switches'
zeros are not significant at that rate (a run of 18 has none one time in three).

The hand-off is older than the fifth round (`62683fa`, in `13057a4` too): the CPU part's thread
writes a layer's sum straight into the next layer's input in VRAM, over the card's BAR, as
posted writes; then a store fence; then it sets the event, which the driver keeps elsewhere. The
GPU's join waits for the event alone, and nothing else in the engine writes that memory or reads
it before the event. The fence orders the two as the processor sees them; that it does not order
their arrival at the card, so that the GPU can find the event set while some of the sum is still
on its way, is the reading of the counts here, not a separate proof. `kbench barrace`, the
same hand-off alone (rows written over the BAR, the event set, a kernel behind the GPU's wait
reading them), read 0 of 400,000 rounds otherwise than written, of four rows and of one, with the
CPU idle and with 12 busy loops, and 0 of 150,000 with a kernel reading 1 to 64 MiB of VRAM before
each wait: alone, with the CPU's other threads at rest, the writes always arrived first. **The
fix**: the CPU part reads the last word of the sum back over the BAR before it sets the event
(`gpu::landed`; `KEYHOLE_JOIN_READ=0` turns it off). The link delivers a read after the posted
writes sent before it, so once the word is back the sum is in VRAM. What the GPU held in place of
the sum was not seen: the run that recorded it parted only before that record said what it was.

| the fix, 12 busy loops | processes | trials | as the first | the GPU's copy of a sum otherwise than written |
|---|---|---|---|---|
| on (the default now) | 4 | 68 | 68 | none |
| off, as before (the rows above) | 7 | 113 | 107 | 1 of the 2 runs that recorded it |

At 5.3% 68 trials have none one time in 40. Its cost, Qwen4-35B-A3B's 4-bit-experts file with the
head as the app runs it (600 tokens following a kept chat text, `--ctx 262144`, one job, off and on
in turn): written 151.04 and 150.71 tok/s off, 152.71 and 150.55 on, no difference beyond the
runs' spread. In `kbench barrace` the read added 0.3 us to a round of four rows and 1.4 us to one
of a row.

```
$E back $MFLASH $F/qwen-warm-wiki-300.bin $F/qwen-ref-code-tokens.bin --vram-gb 9 --still --batch 4 --tokens 8 --at 40 --trials 17   # 175 s under 12 busy loops
engine/target/release/kbench.exe barrace 100000 256 4 [read] [busy=MIB]
```

Not run: the gate's three variants and the unit tests on the final code; the CPU part of a
checking run in halves and the drafting head's hand-offs, which write into RAM and the join
copies, and are not changed.

## Deeper passes where the head is sure: faster on one reply, not where it counts

What was tried: a pass that drafts past three, with a stop rule by depth. Since 2026-11-30 a pass
costs far less than it did when three drafts were chosen (the checking run in halves, the moves
packed beside the draft steps), and on the code reply never waiting, the head's fourth to seventh
drafts are kept about as often as its first three (0.84, 0.86, 0.88, 0.87, 0.87, 0.73, 0.86 by
depth with seven always drafted). The rule now in the engine, for `--draft K` above three
(`engine/src/qwen4.rs`, `DEEP`): past the third draft a pass drafts on only while the head's
confidence stays at 0.7 or above, or the mode's floor where that is higher; where the caller draws
and no call is being written, it stops at three. The default stays three drafts, for the reasons
below. Measured on 2026-12-04, never waiting unless said.

```
$E run $MFLASH $WARMQ $C/qwen-engine/code.bin --tokens 600 --ctx 32768 --ram-gb 24 --no-wait 0 --head $HEAD [--draft 6] [--sure 0.3]
$E run $MFLASH $WARMQ $F/qwen-ref-prose-tokens.bin --tokens 600 --ctx 32768 --ram-gb 24 --no-wait 0 --head $HEAD [--draft 6]
$E run ... --tokens 250 ... --follow $C/qwen-engine/exact-code-250.bin      (and exact-prose-250.bin)
KEYHOLE_SAMPLE=1 KEYHOLE_TURNS=1 bash lab/session.sh qwen session OUT engine/target/release/keyhole-engine.exe --head $HEAD [--draft 6]
```

Never waiting, two runs of a reply are two texts (what arrives in time differs). To compare rules
on one text, a measuring build wrote a run's 600 tokens again token for token (the greedy pick
replaced by the kept token; not in the engine); the same with exact's kept text is `--follow`.

- **The code reply, written again token for token, gains about 5%.** Alternating, three drafts
  against six with the rule: 64.09, 64.48, 64.31, 64.32 tok/s against 66.80, 67.52, 67.97 (64.3
  against 67.4 on average, +4.9%); on a second text 66.74, 68.83, 67.57 against 69.71, 69.18
  (+2.6%). The pass writes 4.35 tokens instead of 3.33. Other rules on the first text, one run
  each: six drafts at 0.5 past the third 67.19 (on the second text 68.62); five at 0.7 65.75;
  seven at 0.7 65.41, at 0.9 65.78; seven with no floor at all (`--sure 0`) 50.98. A pass's fifth
  to eighth positions cost 4 to 16 ms each here, so a further draft pays only where it and all
  before it stay more often than not; chains of the head's confidence of 0.9 and above were kept
  97% of the time.
- **Prose: no faster.** Free runs 52.97 and 52.87 tok/s with three drafts, 55.61 and 55.89 with
  six; but the two rules write two texts, and on one text they write alike: 53.28 against 53.09 on
  the first, 56.04 (three drafts) against 55.61 (six, its own run) on the second.
- **With the Swift adapter** (`KEYHOLE_LORA=models/lora/Qwen3.8-Flash-Next-Swift-1.5-LoRA.gguf`),
  the code reply **2% slower**: free 66.03 and 65.68 tok/s with three drafts, 64.98 with six; on
  one text, alternating, 64.27 and 64.22 against 63.90 and 62.67, and two runs before those 62.63
  and 62.92 (64.2 against 63.0). With the adapter the pass writes 4.14 tokens instead of 3.39,
  and the longer passes cost more than that buys. (The runs on one text overlapped a 63 GB
  download onto the model drive, capped at 100 MB/s; both sides of each pair saw it.)
- **The scripted session, drawn as the server draws: no faster.** Three drafts 43.8, 48.1, 45.1
  and 43.5 tok/s (45.1 on average); six with the rule 44.5 and 41.2. Calls are written up to
  6.0 tokens a pass instead of 3.7 to 3.8, but a pass of seven positions takes 150 to 167 ms
  against 70 for four, the waits for reads alone 48.9 ms against 11.3: in the session the tokens a
  pass wrote past its fourth cost 25.5 and 36.5 ms each, more than a written token's 22.5 and 24.3
  on average. On the code reply they cost 5.6 to 6.6 ms, against about 14.8.
- **A gate on the measured price** (built, measured, taken out): drafting past three only while
  the passes' own times said those tokens cost less, each, than a pass of four's, with one deeper
  pass in sixteen to measure again. On the code reply it never closed (67.64 tok/s); in three
  sessions it stayed mostly open, the deeper passes then buying tokens at 18.0 to 21.4 ms against
  21.9 to 23.0 overall, and the sessions wrote 44.8, 43.4 and 45.7 tok/s, no faster than three
  drafts. Replayed on the two ungated sessions' logs it would have given 45.8 and 45.3.
- **What the copies cost.** Each further draft is a copy of the recurrent layers' state, 118 MB of
  VRAM: with six drafts VRAM holds 2,353 experts instead of 2,482. Six copies with at most three
  drafts wrote the code reply at 64.71 and 64.95 tok/s (three drafts 64.3): the copies alone cost
  little speed. But they cost the never-waiting mode stand-ins: on exact's 250 tokens of the code
  reply, 5.8% of picks not held with six drafts against 5.6% with three (six copies at most three
  drafts 5.8%, five copies 5.7%), the same most likely token at 242 of 249 positions both ways,
  KL 1.76e-2 against 1.35e-2; on the prose reply 6.2% against 6.3%, 236 positions both ways, KL
  2.18e-2 against 1.89e-2. In the sessions VRAM served 43.4 to 48.5% of the written picks with six
  drafts and 44.3 to 48.1% with three, and 8.5 to 10.2% of picks were stood in against 7.4 to
  10.0%: the sessions spread too far to tell.
- **Exact writing gives the same tokens at any draft count.** The hot set pinned (`run
  $F/qwen-warm-wiki-300.bin $F/qwen-ref-code-tokens.bin --tokens 200 --ram-gb 24 --vram-gb 6
  --still --head $HEAD --draft K --save`): the same 198,657,032 bytes at three drafts and at six,
  every written token's logits included (23.05 and 25.30 tok/s). Exact and not pinned, the code
  reply's 300 tokens alternating: 34.29, 33.44, 33.47 tok/s with three drafts against 34.97,
  36.20, 34.26 with six (+4.2%, under the download); the two texts differ at one token of 300
  (position 221), since the two hot sets differ by 129 experts and their logits in the last bits.
  Exact mode's default was left at three: its sessions and its prose were not run.
- **Gates.** `f6619eb5c28cdb77` (nothing moving), `17824bbef4fa73ec` (experts moving),
  `2ccb92608d152a86` (going back), `44fb1d4e934ae8fc` (going back at `--vram-gb 5`, with the head
  and without); the unit tests, 151 passed (153 with the day's later changes merged, the gates
  again the same).
- **Why the default stays three.** The rule wins only on the code reply without the adapter; the
  daily setup with the adapter loses 2%, prose and the session gain nothing, and never waiting
  stands in for more picks where its VRAM is smaller. `--draft 6` is there for code written
  without the adapter.
- **Not measured:** a Claude Code session; six drafts at SURE's 0.3 at every depth (`--sure 0.3`)
  on a quiet machine. Under the download, on the first text, alternating with the rule: 63.37,
  63.09, 63.38, 59.22, 58.48 tok/s against 65.79, 60.24, 58.60, 65.68, 61.67, 59.14, too spread to
  tell.

## A pass's checking run, part by part: the CPU's experts set its pace (2026-12-04)

What a pass of four positions spends, from the stamps the engine already has, and what was
tried against it. Never waiting with the head, 24 GB of RAM, a context of 32,768; every run 600
tokens of the code reply (or prose, or with the Swift adapter where said), each one rig job of
two or three runs alternating builds.

```
KEYHOLE_TIMES=1 [KEYHOLE_LORA=models/lora/Qwen3.8-Flash-Next-Swift-1.5-LoRA.gguf] $E run $MFLASH $WARMQ $C/qwen-engine/code.bin --tokens 600 --ctx 32768 --ram-gb 24 --no-wait 0 --head $HEAD
$E run $MFLASH $WARMQ $F/qwen-ref-prose-tokens.bin ...                                     (prose, the same flags)
$E run $MFLASH $WARMQ $C/qwen-engine/code.bin --tokens 200 --ctx 32768 --ram-gb 24 --vram-gb 6 --still --head $HEAD --save RUN.bin   (exact, the bits)
engine/target/release/kbench.exe gaps                                                       (the hand-off alone)
```

**Where a pass of four goes** (main 7823075, the code reply, 157 passes of four in each of two
runs, ms a pass):

| part | ms |
|---|---|
| drafting: three draft steps, the moves planned and packed beside them | 6.09 |
| the rows, the read-ahead, to the first submission | 1.25 |
| the layers: the checking run in halves | 42.13 to 42.81 |
| the moves counted | 1.35 to 1.48 |
| until the logits are in RAM (the output, 1.39 on the GPU's clock) | 1.67 |
| copying the logits out | 1.19 to 1.35 |
| the caller's picks, taking back | 0.34 |
| **the pass** | **53.4 to 54.3** |

Inside the layers, ms a run in halves over the 48 layers (`KEYHOLE_TIMES`' line "checking runs in
halves"): on the GPU's clock A up to its router 11.2 to 11.3, the wait for the mask 6.2 to 6.5, A's
picks and hand-off 0.70, B's join 0.08, B 11.7 to 11.9, both halves' experts 6.2, A's join 6.4 to
6.7; on the CPU's, idle until A's picks 6.2 to 6.4, A's part 17.8 to 18.1, idle until B's picks 1.9
to 2.0, B's part 16.9 to 17.2. The CPU's experts that RAM holds take 27.8 ms a pass at 44.6 to 44.8
us an expert, against a floor of 44.0 at the RAM's 62.8 GB/s (results/qwen-kernels.md): **the pass's
pace is the CPU's, and its experts are at the RAM's rate.** Of the CPU's idle until A's picks, some 4
ms a pass is not idle: it puts the moves' leavers into RAM from VRAM's copies (1.11 to 1.16 ms a
position).

- **"The wait for the mask"** (13.6 ms a run at eight positions) is the GPU waiting for the CPU.
  Never waiting, A's picks of layer l go through layer l's mask (what VRAM and RAM hold), which the
  CPU writes at the end of B's part of layer l − 1, once B's picks are known and the store has been
  asked as for a run in one piece, so that the mask is the one-piece run's. The GPU reaches it after
  A's runs up to the router (0.23 ms a layer) and waits there while the CPU finishes B (0.36 to 0.38).
  On the pass's critical path it costs the round trip that follows: the CPU sets B's event, the GPU
  copies the mask and runs A's picks, and only then can the CPU start A's part of layer l, 0.13 ms a
  layer of the CPU's idle above.
- **The halves against a run in one piece.** On this card only a first half of two positions is made
  (a row of 112 bytes is bound 32 bytes at a time, so h must be even): `KEYHOLE_HALVES=1` or `3` runs
  in one piece. In one piece a pass of four took 56.9 ms against 54.7 in halves (one pair, main
  be574dd), and the CPU's experts 25.6 ms against 28.8: an expert both halves pick is read from RAM
  twice. The halves still win, by 2.2 ms a pass.
- **The hand-off alone is not the cost.** `kbench gaps`: the CPU sets its event, the GPU (waiting)
  runs a kernel, copies a word into RAM and signals: 7.6 us at the median. The waits above are the
  two sides waiting for each other's work, not for the events.

**Built: the logits straight into the model's list** (engine/src/qwen4/step.rs). A run's logits
were made into a list of their own first, 4 MB for four positions and new memory every time; read
straight into `logits`, which keeps its room, the copy out of a pass of four takes 0.17 to 0.22 ms
against 0.96 to 1.35 before it, in every run measured (some ten of each). The same numbers in the
same order:

| tok/s, never waiting with the head | main | the branch |
|---|---|---|
| code reply, one job: main first | 62.69 | 64.29 |
| code reply, one job: the branch first | 61.65 | 62.35 |
| code reply, the change alone on be574dd (two jobs) | 61.57, 62.10 | 63.91, 64.29, 61.38 |
| prose (the two texts differ: 196 and 200 passes) | 49.67 | 54.90 |
| code reply with the Swift adapter | 59.58 | 59.29 |

The gain is the part's 0.8 to 1.2 ms of a 53 ms pass, about 2%, at the edge of what two runs tell
apart. With the adapter the branch's load held 2,427 experts in VRAM against main's 2,461 (the
driver's budget at the load), and its layers took 45.23 ms a pass against 42.39: that pair shows the
budget, not the change.

**Exactness.** Exact, the hot set pinned at 6 GB, still, with the head (63 passes in halves): the
saved logits of 200 positions are the same 189.5 MB on main and on the branch (`cmp`). The gates
print today's hashes on the branch (main 7823075 merged): `f6619eb5c28cdb77` one token at a time,
`--batch 4` and `--batch 46`; `17824bbef4fa73ec` experts moving; `af0aea7703ac6ea4` with `--trades 0`;
`0887f49479e0968f` with a budget of 8, all picks and a KL of 1.3e-9; going back `2ccb92608d152a86`,
and `44fb1d4e934ae8fc` at `--vram-gb 5` with the head; the unit tests, 154 passed.

**Tried and taken out** (`docs/negative-results.md`):
- *The mask before B's experts.* B's part asked the store, read behind the run and wrote the next
  layer's mask before computing B's experts (the store's state at that point is the same as after
  them, so the mask and the bits are the same), with an event of its own. The GPU's wait for the mask
  fell from 6.1 to 7.0 ms a run to 0.09 to 0.11, but it then waited at B's join instead, and the
  CPU's idle until A's picks fell only from 6.0 to 6.6 to 5.2 to 5.8: A's runs of the next layer (0.23
  ms) now stood where B's CPU part is short. The layers: 41.51 ms a pass against 42.07 (the same build,
  the mask after B) and 42.85 (the build before), and in another job 42.80 against 43.42, inside the
  0.8 ms by which two runs of the same schedule differ; prose 53.66 and 48.88 tok/s against 52.16.
- *B computing A's experts first,* the last A computed first, while they may still be in the
  processor's cache: B's part 18.07 ms a run against 17.78 without (one pair). Nothing.

**Not checked:** a Claude Code session; whether the CPU's idle until A's picks could take more of the
moves' copies (it is where they are done now); a first half of one or three positions, which would
need the 112-byte rows padded to 128 (open.rs).

## The head's drafts over a list of tokens: faster on the code reply, not on prose or with the adapter (2026-12-04)

A draft step computes the head's logits over all 248,320 tokens from its own Q4_0 output matrix
(357.6 MB; `docs/qwen4-mtp.md` §14), and a step takes 1.13 ms on the GPU's clock
(`KEYHOLE_HEAD_TOP=map`, the code reply, 300 tokens). With `KEYHOLE_HEAD_LIST=K` the head's output
holds the rows of a list alone: the first K tokens of the vocabulary by number and every control and user-defined token (the chat format's, the tool calls', the thinking
tags); its ten most likely are found among them (engine/src/qwen4/open.rs, `head_list`; draft.rs,
`Head::list`). A token outside the list is never drafted; the model checks every draft. The room
the matrix leaves goes to experts. Off unless set.

```
KEYHOLE_HEAD_LIST=65536 KEYHOLE_TIMES=1 $E run ...                    (the commands of the section above)
KEYHOLE_HEAD_LIST=65536 $E run $MFLASH $WARMQ $C/qwen-engine/code.bin --tokens 250 --ctx 32768 --ram-gb 24 --no-wait 0 --head $HEAD --follow $C/qwen-engine/exact-code-250.bin
```

How much of a text's tokens lie below K by number alone (600 written tokens): the code
reply 93.0% below 16,384, 97.0% below 32,768, 99.2% below 65,536; prose 84%, 89%, 93.5%, where the
chat format's tokens and token 242,476 make 4 to 5% of prose's.

| never waiting with the head | without the list | the list at 65,536 (65,569 tokens, 94.4 MB) |
|---|---|---|
| code reply, tok/s, three jobs | 63.88, 64.29, 62.35 | **67.16, 66.26, 66.61** |
| its tokens a pass; drafting, ms a pass | 3.33; 6.00 to 6.15 | 3.35; 5.69 to 5.74 |
| experts in VRAM; picks stood in for | 2,461; 6.4% | 2,557; 5.8% |
| prose, tok/s, two jobs (each run its own text) | 53.20, 54.90 | 53.84, 52.36; 49.81 |
| its tokens a pass; drafting | 2.75, 3.00; 6.20, 5.92 | 2.74, 2.64, 2.67; 4.26 to 4.34 |
| code reply with the Swift adapter | 59.29 (3.26 a pass) | 59.25 (3.16 a pass) |
| exact, 300 tokens | 34.29 | 33.23 (drafting 2.51 ms a pass against 4.15) |
| never waiting against exact's 250 tokens: the same most likely token; KL | 96.8%; 1.86e-2 | 98.0%; 1.32e-2 |

At 32,768 (32,801 tokens) the code reply wrote 61.77 tok/s at 3.17 tokens a pass (one run): the
drafts lost cost more than the steps gain.

- **The code reply gains 3 to 7%**, from both sides of the list: the draft steps are 0.3 to 0.5 ms a
  pass shorter, and VRAM holds 96 more experts, which serve 0.6 points more of the picks (the layers
  40.4 to 40.9 ms a pass against 42.0 to 42.6).
- **Prose loses drafts**: 2.64 to 2.74 tokens a pass against 2.75 and 3.00, and with the adapter the
  code reply's 3.16 against 3.26. Neither gains; one prose run lost 9%. A list by token number covers
  prose too thinly, and the records' texts (some 20,000 tokens) are too few
  to rank a list by counts; another engine for this model builds its list of 40,525 tokens from a
  corpus (`docs/prior-art.md`, "Strata").
- **Exactness.** Off unless set, so nothing moves: the gates above were run without it. Set, exact
  mode writes the same tokens (100 passes of 3.00 tokens both ways); never waiting it is no further
  from exact on the code reply (above), and stands in for fewer picks or as many on every text measured.
- **Not measured:** a Claude Code session; a list ranked by counts over a large corpus; a list that
  adds the tokens of the conversation itself.

## Drafts copied from the context: a file written again at 240 tok/s for 125, the prompts of record as before (2026-12-04)

A pass writes as many tokens as its checking run keeps, and the head's drafts give 1.6 to 2.1 tokens
a pass on Qwen4-35B-A3B. Where a reply repeats what the context holds (a file written again with a
change, an edit's old text, a path, a quoted block), the tokens that followed the same words earlier
are a second source of drafts (prompt lookup decoding, `docs/prior-art.md`). Built in
`engine/src/qwen4/lookup.rs` and `draft.rs` (`Qwen4::drafts`), for `run`, `chat` and `serve`: on
wherever a pass writes exactly, off with `KEYHOLE_LOOKUP=0`; never waiting off unless `KEYHOLE_LOOKUP`
is set (1, or a floor). The model checks every draft, so the text is the text without them.

**The design.**

- **The match.** The engine holds the context's tokens (`batch`, `step` and a pass add them,
  `rewind` and `reset` cut them) and, for runs of 2, 4, 8, 16 and 32 tokens, the latest position
  where each run ended. A pass on token t looks up the longest of those runs that ends with t,
  measures the match back from its latest earlier place (up to 64 tokens), and proposes the tokens
  that followed that place. A copy may run into what it copies (a repeated pattern).
- **The guard: how far to copy.** A copied draft has no probability; the match's length stands in
  for it. In a replay of the recorded sessions (the data of `lab/qlookup.py`, by match length) the
  token after a match of 2 tokens was the copy's 33% of the time, of 3 52%, 4 to 5 61%, 6 to 7 72%,
  8 to 11 77%, 12 to 15 86%, 16 to 31 90%, 32 or more 98%; and once a copied draft is the text the
  match is a token longer, which fits the replay's deeper drafts (after a match of 8 to 11 the
  first two copies were both kept 65% of the time, three 48%). The guard starts from that table and
  counts, by the match's length when each copied draft was checked, how often it was kept (the
  table weighs as four drafts of a class; past 64 drafts a class's counts are halved). A pass copies
  while the product of those chances over its copied drafts stays at a floor: what a further
  position of a pass costs against a written token. On the 4-bit file that is 2 to 3.5 ms against
  8.2 to 9.7 (0.3), on the 8-bit file 6 to 9 ms against 13 to 15 (0.55; `results/qwen4-35b.md`,
  "The experts in 4 bits"); the floor is the line through those two points by the share of the
  passes' picks that VRAM did not serve, held to 0.3 to 0.9 (`Lookup::floor`; `KEYHOLE_LOOKUP=P`
  sets it). It counts picks, not time, so two runs of the same text draft alike. The runs below
  printed floors of 0.32 to 0.36 on the 4-bit file and 0.55 on the 8-bit one.
- **The head and the copy.** Where the copy's first draft has a chance of 0.9 or more (a match of 16
  tokens or more, by the table), the copy drafts alone and the head's step is its cache entry only
  (a step costs 0.8 to 1.0 ms). Else the head drafts as before, and while each of its drafts is the
  copy's next, the copy carries on: past the head's third step, or from the draft where its chance
  reaches 0.9, with no step of the head's. A draft both make stays where the head's confidence or
  the copy's chance keeps it. Where the head drafts another token the copy is dropped and the head
  goes on as before. At most 7 drafts a pass, a short run of 8.
- **What it costs.** A run of 8 positions needs eight copies of the recurrent layers' state where
  three drafts need four: four more of 65.9 MB on this model (30 layers of 2.2 MB), the room of 149
  experts of the 4-bit file and 79 of the 8-bit one; on Flash-Next four of 118 MB, 170 experts. The
  loads below held 152 experts fewer with it (4,968 against 4,816, 4,970 against 4,815, 4,952
  against 4,800) and 80 fewer on the 8-bit file (2,632 against 2,552). Where copying is off the load
  is as before.

**Measured.** Main's behaviour is `KEYHOLE_LOOKUP=0` of the same build (the switch takes every
line of the copy out: no history, no further copies of the state). One run each, a rig job each or
two, the most likely token, 600 tokens, the 4-bit-experts file:

```
D=models/Qwen4-35B-A3B-GGUF; MQ4E=$D/Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002.gguf
[KEYHOLE_LOOKUP=0] KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 $E run $MQ4E \
    engine/fixtures/qwen4-35b-warm-wiki-1200.bin PROMPT --tokens 600 --ctx 131072 --ram-gb 24 --batch 1024 \
    --head $D/mtp-Qwen4-35B-A3B-Q8_0.gguf [--temperature 1 --top-p 0.95 --top-k 20 --seed 1]
```

The two prompts that repeat are tracked: `engine/fixtures/qwen4-35b-copy-again.bin` (3,322 tokens)
and `qwen4-35b-copy-edit.bin` (3,331), each Qwen4-35B-A3B's chat format with effort off (`<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n<think></think>`)
around "Here is the file engine/src/qwen4/keep.rs of a Rust project:", the file as of commit
e3a246e (207 lines) in a ```rust block, and either "Write out the whole file again with one change:
rename the method `pin` to `hold`, where it is defined and where its documentation names it. Reply
with the complete file in one code block and nothing else." or "Change `restart` so that it measures
how long it takes and prints that with eprintln! just before it returns. Show the edit as the old
lines, exactly as they are in the file, in one code block, and then the new lines in another.",
made by `$E tokens $MQ4E @TEXT OUT.bin`. The prompts of record that repeat little:
`$C/qwen-keep/chat.bin` (10,000 tokens of a session) and the code prompt
(`engine/fixtures/qwen-code-prompt.bin`, 1,354 tokens).

| the most likely token | without: tok/s (ms a token); tokens a pass | with the copies | copied drafts made, kept |
|---|---|---|---|
| keep.rs written again | 125.40 (7.97); 2.73 | **239.81 (4.17); 7.41** | 507, 500 (74 passes, 71 without a step of the head's) |
| an edit's old lines | 130.99 (7.63); 2.55 | **245.40 (4.07); 7.50** | 513, 509 (74, 73) |
| the session-like prompt | 100.58 (9.94); 1.64 | 100.90 (9.91); 1.67 | 33, 22 (6, 3) |
| the code prompt | 119.75 (8.35); 2.08 | 121.14 (8.25); 2.14 | 2, 2 (2, 0) |
| drawn as the server draws (seed 1): keep.rs again | 136.89 (7.31); 2.50 | **248.44 (4.03); 6.98** | 509, 495 (73, 72) |
| drawn: the session-like prompt | 105.28 (9.50); 1.56 | 102.61 (9.75); 1.47 | 13, 9 (4, 0) |
| the 8-bit file (`KEYHOLE_WARM=64`), the code prompt | 84.32 (11.86); 2.23 | **88.90 (11.25); 2.44** | 100, 80 (16, 14) |

(The two drawn rows had a fault found on 2026-12-06: `run` read the sampler's `--top-k 20` as the
attention's budget too, 20 positions for 2,048; `results/README.md`, "The drawn runs' budget". Both
columns had it, so with the copies against without stands; the tok/s are not the model's.)

- **Where the reply repeats, nearly twice as fast.** Of the passes on keep.rs written again, 72
  checked 8 positions and kept 7.90 tokens a pass, at 31.1 ms a pass where a pass of 4 cost 24.0
  without the copies: past the fourth, a position costs 1.8 ms. The edit's 73 passes of 8 kept 7.95
  at 30.8 ms. On the GPU's clock a written token fell from 5.95 ms to 3.49.
- **Where it repeats little, no loss.** The code prompt wrote the same text a little faster (the
  copies' 2 drafts and the head's own; a pass of each length cost what it cost without: 14.2, 16.7,
  19.9, 22.0 ms against 13.9, 16.7, 19.7, 22.6). The session-like prompt's two texts part at token 73,
  where two tokens are near a tie and the two loads held other hot sets (below); the speed is the
  same. Drawn, the texts part from the start, and with them how often the head drafts (250 passes
  of one position against 197); compared as the records compare drawn runs, by what a pass of each
  length cost: 12.4, 16.4, 19.1, 20.7 ms with the copies, 12.8, 16.4, 19.1, 20.7 without. The 152
  experts the copies take cost 0.6 to 0.8 points of the picks VRAM served (86.1% against 86.9%,
  88.1% against 88.7%), which did not show in the speed.
- **On the 8-bit file**, where a further position costs 5.6 ms (a pass of 8: 55.4 ms, of 4: 32.8),
  the floor rose to 0.55 as the line says, and the code prompt's reply copied 100 drafts and kept 80:
  5.4% faster. Its two texts also part at a near tie (hot sets of 2,552 and 2,632 experts).
- **Exactness.** With the hot set pinned and no expert moving (`--vram-gb 8 --still`: 4,521
  experts in both loads), 150 tokens kept with `--save` (every token's logits) are the same bytes
  with and without the copies, on keep.rs written again (23 passes of 6.52 tokens against 56 of
  2.68), and on the session-like prompt, where with nothing moving VRAM served under half of the
  picks, the floor rose to 0.90 and nothing was copied (`cmp`). Without the pin the loads differ by the copies'
  room, and a near tie can then fall the other way, as it does between any two hot sets
  ("A hot set of another size moves a pick"). The gates, on this build: Qwen4-35B-A3B's 8-bit file
  `c01cb1a95f03ab1d` and the 4-bit one `7b1ae35bde8da98a` (all 1,840 picks, KL about 1e-9; neither
  loads the head, so the copies are not in them); `engine back` on Flash-Next with the head and the
  copies on (`--vram-gb 5 --still --batch 4 --tokens 8 --at 40 --head $HEAD`), `the same bits at 9
  of 9 rows`, `44fb1d4e934ae8fc` (its `--batch 4` holds a short run to 4 positions, so it copies at
  most 3); `cargo test`, 150 passed, among them the copies' own four.
- **Not checked:** never waiting (the copies are off there unless set; measured since, in the next
  section: they stay off); Flash-Next with the head exactly (`qwen-exact`; its 170 experts' room
  was not weighed); a session, whose tool calls are where copies should pay (in a real session
  on this model's 4-bit file, 634 of one reply's 642 tokens were calls); the 8-bit file on the texts that repeat;
  more than one seed drawn; a checking run of 5 to 8 positions in halves (`KEYHOLE_HALVES` other
  than 0: its halves are made for first halves of up to 3 positions); the match rules' constants
  (the runs looked up, TRUST at 0.9, the guard's weight and memory) were set from the replay, not
  tuned on the engine.
- `engine tokens MODEL TEXT|@FILE [OUT.bin]` reads its text from a file and writes the prompt file
  `run` reads. With `KEYHOLE_TURNS`, a server's line for the tokens written before a prompt adds how
  many of the drafts were copied and kept.

## Copied drafts never waiting: off by default on both models (2026-12-04)

Never waiting, a wanted expert in neither VRAM nor RAM is stood in for, so the shape of a pass (how
many positions it checks) and the room in VRAM move which picks are stood in for, and with them the
text. A change there goes on by default only if the share of picks stood in for is no worse, the
distance from exact is no worse (the same most likely token at as many positions, the mean KL no
larger) and it is faster. The copies of the section above meet none of the three on Flash-Next's
`qwen`, and miss the distance on Qwen4-35B-A3B's `qwen4-35b`: they stay off never waiting
(`KEYHOLE_LOOKUP=1` turns them on). One build (main `cf4d165`), copies off (`KEYHOLE_LOOKUP=0`)
against on (`=1`), one rig job a pair or a session:

```
F=engine/fixtures; HEAD=models/Qwen3.8-Flash-Next-GGUF/mtp-Qwen3.8-Flash-Next-Q4_0.gguf; FN=(--ctx 32768 --ram-gb 24 --no-wait 0 --head $HEAD)
KEYHOLE_LOOKUP=0|1 KEYHOLE_TIMES=1 $E run $MFLASH $WARMQ $C/qwen-engine/code.bin "${FN[@]}" --follow $C/qwen-engine/exact-code-250.bin   (prose: $C/qwen-ref/prose-tokens.bin, exact-prose-250.bin)
$E run $MFLASH $WARMQ $F/qwen-copy-again.bin --tokens 250 --ctx 32768 --ram-gb 24 --save AGAIN.bin; KEYHOLE_LOOKUP=0|1 $E run $MFLASH $WARMQ $F/qwen-copy-again.bin "${FN[@]}" --follow AGAIN.bin
KEYHOLE_LOOKUP=0|1 KEYHOLE_TIMES=1 $E run $MFLASH $WARMQ $F/qwen-copy-again.bin --tokens 600 "${FN[@]}"   (and $F/qwen-copy-edit.bin)
KEYHOLE_LOOKUP=0|1 KEYHOLE_TURNS=1 KEYHOLE_TIMES=1 bash lab/session.sh qwen session OUT engine/target/release/keyhole-engine.exe --head $HEAD
```

Flash-Next's tokenizer gives the Qwen4-35B-A3B prompts' tokens exactly (`engine tokens $MFLASH
@TEXT`, `cmp`), but its chat format with thinking off has no system turn and ends
`<think>\n\n</think>\n\n`; the same two texts in it are `$F/qwen-copy-again.bin` (3,311 tokens) and
`qwen-copy-edit.bin` (3,320).

| Flash-Next, `qwen` (never waiting, the head) | copies off | copies on |
|---|---|---|
| experts in VRAM at the load: the code, copy, prose prompts | 2,459; 2,307; 2,775 | 2,288; 2,134; 2,605 |
| exact's code reply followed: the same most likely token; KL; picks stood in for; tok/s | 242 of 249; 1.47e-2; 5.7%; 60.16 | 241; 2.04e-2; 5.9%; 59.60 |
| exact's prose reply followed | 237; 2.22e-2; 6.2%; 43.32 | 239; 2.19e-2; 6.4%; 42.31 |
| exact's keep.rs written again followed; and tokens a pass | 249; 5.1e-5; 10.7%; 49.55; 3.97 | 249; 3.5e-5; 11.5%; 52.23; 6.58 |
| keep.rs written again, 600 tokens (the same text both ways): tok/s, a pass, stood in for | 54.79; 3.97; 8.5% | 56.08; 6.90; 9.1% |
| an edit's old lines, 600 tokens (the same text) | 57.53; 3.97; 8.3% | 61.24; 7.23; 8.9% |
| the scripted session, two runs: tok/s (tokens written) | 42.8, 44.3 (1,099) | 39.9, 41.8 (1,309) |
| its replies 1 to 7: tokens a pass; VRAM's share of the picks; stood in for | 3.51; 45.8%; 10.09% | 3.63; 42.4%; 10.83% |

- **Why it loses.** The four further copies of the recurrent state take 170 experts' room, and never
  waiting stands in for more picks on every text: 0.2 points more on the code and prose replies, 0.6
  to 0.8 on the texts that copy. The code reply copied 4 drafts and moved further from exact all the
  same. And a pass of eight costs here what its tokens are worth: on keep.rs 131 to 136 ms against
  72.5 to 80.1 for a pass of four, the four further positions 13 to 14 ms each (on Qwen4-35B-A3B's
  4-bit file, exact, 1.8), as each brings picks that memory does not hold. In the session the
  passes of eight cost 167.8 and 188.8 ms for 8 tokens, 21.0 to 23.6 ms a token, where a pass of four
  cost 21.7 to 23.4 ms a token; and a pass of four cost 86.4 and 90.2 ms against 79.3 and 85.3
  without the copies. The guard's floor was 0.90 there (VRAM served under half of the picks), so
  only matches of 16 tokens or more were copied: 122 drafts, 115 kept.
- **The session.** Never waiting writes the same text in every run of the same load: each side's
  two runs wrote the same tokens, and the two sides part from the third reply on, where the run
  with the copies wrote 248 tokens and a call and the one without ran to its limit of 384. On the
  first two replies, the same text on both sides, 11.6% and 11.9% of picks were stood in for with
  the copies, 11.2% and 11.7% without.
- **Within the head's own room** (measured with a build that capped the copies at the head's three
  drafts, so that the load holds as many experts as without them; not kept): the code and prose
  replies made the same drafts and wrote the same text as without copies (242, 1.47e-2, 5.7%; 237,
  2.22e-2, 6.2%); keep.rs written again 249, 4.7e-5, 10.6%, but 3.79 tokens a pass against 3.97 and
  44.59 tok/s against 49.55 (one run): there the head alone already keeps 3.97 tokens of a pass of
  four. The session 44.1 tok/s (1,545 tokens, its own text from the third reply; 2.92 tokens a
  pass, 8.10% stood in for). Nothing to gain.

The same on Qwen4-35B-A3B's 8-bit file never waiting with the head, as `chat.sh qwen4-35b` starts
it (`KEYHOLE_BAR=0 KEYHOLE_TABLE=1 KEYHOLE_WARM=64 KEYHOLE_HEAD_LIST=65536`, `--ctx 32768 --ram-gb 24
--no-wait 0 --head $D/mtp-Qwen4-35B-A3B-Q8_0.gguf`), against its exact runs kept with the same
environment and no head (`--tokens 250 --save`) after `$F/qwen-code-prompt.bin` and
`$F/qwen4-35b-copy-again.bin`; the session by `lab/session.py session ENGINE OUT MODEL WARM FLAGS`
(lab/session.sh starts Flash-Next alone). The third column is the build capped at the head's room.

| Qwen4-35B-A3B, `qwen4-35b` | copies off | copies on | within the head's room |
|---|---|---|---|
| experts in VRAM: the code, copy prompts | 3,008; 2,890 | 2,928; 2,810 | 3,009; 2,890 |
| exact's code reply followed: the same token; KL; stood in for; tok/s | 248 of 249; 2.24e-3; 0.2%; 93.06, 87.01, 87.28 | 246; 2.60e-3; 0.2%; 85.86, 87.79 | 248; 2.43e-3; 0.2%; 88.14 |
| exact's keep.rs written again followed; tokens a pass | 249; 5.0e-7; 0.3%; 74.11, 69.98; 2.91 | 249; 3.7e-7; 0.3%; 93.34; 6.76 | 249; 4.5e-7; 0.3%; 84.27; 3.85 |
| the scripted session: tok/s (tokens); a pass; stood in for | 76.4, 76.2 (1,300, the same text); 2.44; 0.13% | 78.0 (1,288); 2.72; 0.15% | 78.4 (1,206); 2.49; 0.14% |

- VRAM and RAM hold nearly all of this file's experts, so never waiting stands in for 0.1 to 0.3% of
  picks either way. But with the copies the code reply is further from exact in each of its runs
  (246 against 248 of 249, KL 2.60e-3 against 2.24e-3: the load holds 80 experts fewer), and no
  faster; a file written again is 26 to 33% faster and the session 2% (another text from its second
  reply). Within the head's room no expert is lost, but where the copy agrees with the head a pass
  keeps a draft the head alone would have stopped before (220 drafts made against 214 on the code
  reply, none copied), so the passes and with them what is stood in for change: KL 2.43e-3 against
  2.24e-3, the same most likely token at 248. A file written again is 14 to 20% faster there, the session
  78.4 tok/s (its own text from the fourth reply). Both forms fail "the mean KL no larger" on the
  code reply.
- **Not checked:** prose on Qwen4-35B-A3B; a session drawn as the server draws, or with the Swift
  adapter; the code reply's second job on this model ran each side twice and kept the file of the second run only;
  the state's further copies anywhere but in VRAM.

## Not measured yet

Tasks answered never waiting; a long session of Claude Code; any task
answered by the big model; a batch longer than 46 against the lab (only against the
engine's own steps); every row but the first of the combinations in `docs/qwen4-mtp.md`.
