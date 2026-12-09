# Benchmarks

Every number here was measured on one PC and is written in a record under `results/`, with the
command that produced it. The records are lab notes kept as the work went; this page collects the
numbers a reader asks for first. The speeds of the day for the default mode are in
[results/now.md](../results/now.md), which wins where the two differ. How to read the records themselves (the variables their
commands use, the gates, how far a timing can be trusted, and that the commit hashes in them name
the development history before publication) is in `results/README.md`. Most numbers here are one
run: a difference under about 0.5 tok/s is not one (`results/qwen.md`, "A token outside the
drive", its part on a step's moves).

## The reference PC

The only PC tried.

| Part | What | Measured |
|---|---|---|
| GPU | AMD Radeon RX 7900 GRE, 16 GB, through Vulkan; driver Adrenalin 26.11.2 | the card reads 565 to 568 GB/s, 98% of its rated 576 (`results/qwen-kernels.md`); the driver gives 15.46 to 15.86 GB of it (`docs/setup.md`) |
| CPU | AMD Ryzen 7 7800X3D, 16 hardware threads | |
| RAM | 32 GB of DDR5-6000, two channels | 61 to 63 GB/s to the CPU from 2 threads on, whatever reads it, where two channels carry 96. The link between one core die and the memory controller (64.29 GB/s in a public measurement on a 7950X3D) was the suspect, but with the fabric clock raised from 2,000 to 2,133 MHz the rate stayed the same, so the cause is not known (`results/qwen-kernels.md`, the second pass; [results/now.md](../results/now.md)) |
| Drive | Fanxiang S790, 2 TB, NVMe | 6.5 GB/s on the model file with 8 readers (`results/qwen.md`, 2026-11-25); random reads of 0.92 MB with 8 in flight: 4.43 GB/s (three more runs: 4.06, 4.54, 4.70), 4.8 at most with more in flight (`results/qwen-served.md`, 2026-11-27) |
| PCIe | slot set to Gen4 in the BIOS | uploads to the GPU at 19.1 GB/s; at the BIOS's Auto setting the link ran at Gen1, 7 times slower (`docs/setup.md`) |
| OS | Windows 11 | |

(The CPU is named in `engine/src/mxfp4.rs`, its threads in `results/archive/engine.md` section 4, the drive
in `results/models.md`.)

The engine runs two families. The first sections are Qwen3.8-Flash-Next, `ggml-org/Qwen3.8-Flash-Next-GGUF`
at revision `a3e717e66206`, IQ4_NL, 102 GB in two files: experts in IQ4_NL, the rest mostly Q8_0
(`results/models.md`); it runs with 24 GB of RAM for experts and a context of 32,768 unless a line says
otherwise. [Qwen4-35B-A3B's numbers](#qwen4-35b-a3b) follow them, with their own files and settings. The
numbers of gpt-oss, Ornith-1.5, Qwen3.8-27B and the first OLMoE studies, models the engine no longer runs,
are in `results/archive/` ([archive/README.md](../results/archive/README.md)).

## The headline numbers

`E` is the engine (`engine/target/release/keyhole-engine.exe`), `MFLASH` the model's first file
(`models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf`), `WARMQ` the warm-up
file (`engine/fixtures/qwen-warm-wiki-1200.bin`), `F` `engine/fixtures`. `C` is `results/cache`,
where the lab keeps prepared inputs; it is not shipped (`results/README.md`, [limits.md](limits.md)).
The last column says what a command needs beyond git and the model files.

| What | Result | Command | Needs beyond git | Record |
|---|---|---|---|---|
| A code reply, never waiting (`qwen`): a 1,354-token code prompt, then 250 tokens | **66.78 tok/s** with the drafting head on `4d5c1ad` (2026-12-04; 59.8 to 61.3 on 2026-11-30), **50.6 to 50.9** without (2026-11-30) | `KEYHOLE_TIMES=1 $E run $MFLASH $WARMQ $F/qwen-code-prompt.bin --tokens 250 --ctx 32768 --ram-gb 24 --no-wait 0 [--head $HEAD]`, `HEAD` being the head's file (`mtp-Qwen3.8-Flash-Next-Q4_0.gguf`) | nothing, with the head's file for the first figure | [results/now.md](../results/now.md), "Speed" |
| The same before 2026-11-30: 200 tokens, batch 1024, no head | 42 to 44 tok/s (44.0 in the run of record) | `KEYHOLE_TIMES=1 $E run $MFLASH $WARMQ $F/qwen-code-prompt.bin --tokens 200 --ctx 32768 --batch 1024 --ram-gb 24 --no-wait 0` | nothing | `results/qwen-kernels.md`, the third pass; `results/qwen-lossy.md`, "What the chosen set keeps" |
| The same, lighter weights (`qwen-lean`) | **46.8 and 47.3 tok/s** | the same with `KEYHOLE_IQ4=$C/qwen-lossy/iq4-finer KEYHOLE_KV16=1` | the 4-bit copies (`docs/setup.md`, step 6) | `results/qwen-lossy.md`, "What the chosen set keeps" |
| The same prompt, exact, 250 tokens | **22.8 to 23.5 tok/s** (eight runs) | `$E run $MFLASH $WARMQ $F/qwen-code-prompt.bin --tokens 250 --ctx 32768 --ram-gb 24` | nothing | `results/qwen.md`, "A token outside the drive" |
| Exact in a scripted session (its first five requests, temperature 0), with the drafting head and without | **22.6 and 18.6 tok/s** | `KEYHOLE_TURNS=1 bash lab/session.sh qwen-exact short OUT [ENGINE.exe [--head HEAD.gguf]]`: OUT names its reports, ENGINE.exe is the engine, HEAD.gguf the head's file (`mtp-Qwen3.8-Flash-Next-Q4_0.gguf`) | `$C/qwen-engine/warm-wiki-1200.bin` (the same bytes as `$WARMQ`) and `$C/client/tune-default/001.json` (Claude Code's recorded first request), which the script reads from the cache | `results/qwen.md`, "The head in a session" |
| The same session drawn as the server draws (temperature 1, top-p 0.95, top-k 20), with the head and without | **18.1 and 17.0 tok/s** | `KEYHOLE_SAMPLE=1 KEYHOLE_TURNS=1 bash lab/session.sh qwen-exact short OUT ENGINE.exe [--head HEAD.gguf]` | as the row above | `docs/qwen4-mtp.md`, section 14 |
| The model's 8-bit file, exact (`qwen-q8`): the 4-bit file's kept exact code reply written again, 250 tokens | **11.3 tok/s**; the 4-bit file the same way in the same hour, 21.6 | `KEYHOLE_TIMES=1 $E run $MQ8 $WARMQ $F/qwen-code-prompt.bin --ctx 32768 --ram-gb 24 --follow KEPT.bin`, where `MQ8` is the 8-bit file's first part and `KEPT.bin` the 4-bit file's exact reply, which `run ... --save KEPT.bin` keeps | the 8-bit file, 162.6 GB (`docs/setup.md`, step 4) | `results/qwen-q8.md`, "How fast exact mode writes" |
| Claude Code sessions on this PC, `qwen` | **53.8 tok/s** with the head (26 requests, 2026-12-04); **46.9 and 46.3** (17 and 96 requests) on 2026-11-30, and **42.0** without the head (51 requests) | the server's log, summed (below), or `lab/logparts.py` | a session of your own | [results/now.md](../results/now.md), "Speed" |
| The same before 2026-11-30, contexts of 32,768 and 65,536 (32, 36 and 30 requests) | 32.9, 32.1 and 32.6 tok/s written | the same | a session of your own | `results/client.md`, "Real sessions of Claude Code on the engine", S4, S5 and S6 |
| Reading a prompt | **178.05 tok/s** for the 1,354-token code prompt on `4d5c1ad` (2026-12-04; `results/qwen-read.md`); 170 to 176 on 2026-11-30 | `engine run` as above | nothing | [results/now.md](../results/now.md), "Speed" |
| The same earlier, in pieces of 1,024 | 109 to 112 tok/s for the code prompt (three runs, two records), 151 to 155 for a 2,743-token text | `engine run` as above; the text is `$C/qwen-engine/wiki-tokens.bin` | the text's tokens, `$C/qwen-engine/wiki-tokens.bin` | `results/qwen-read.md`, "The batch's size"; `results/qwen-kernels.md`, "A batch's size" |
| Exactness: 46 tokens against the lab's 32-bit reference | all 2,208 expert picks the same, KL 1.3e-9, hash `f6619eb5c28cdb77` | `$E verify $MFLASH $F/qwen-warm-wiki-300.bin $C/model-check-qwen.bin --vram-gb 9 --still` | the check file, 90,955,088 bytes, written by the lab from the model ([CONTRIBUTING.md](../CONTRIBUTING.md)) | `results/qwen.md`, "Prompts in batches"; `results/qwen-kernels.md`, the fourth pass |
| Exactness against llama.cpp on the same file and tokens | KL 8.42e-4 (its CPU backend) and 7.09e-4 (Vulkan); its two backends 5.42e-4 apart; the same most likely token at 46 of 46 | `$E against $MFLASH $WARMQ $F/qwen-ref-prose-tokens.bin PROSE-LLAMA-CPU.gguf PROSE-LLAMA-GPU.gguf` | llama.cpp's logits on those tokens, two files that its `llama-results` writes (`lab/qwen4-check.sh`) | `results/qwen.md`, "Stage 1" |
| A long text: 2,150 tokens against the reference | no pick differs in the first 1,845 tokens; then a tie of one part in a million, and about 1% of later picks differ | `$E verify $MFLASH $F/qwen-warm-wiki-300.bin CHECK.bin --vram-gb 9 --ram-gb 12 --still --batch 64` | the check file of that pass: 4.25 GB, made in seven jobs and deleted after | `results/qwen.md`, "The indexer" |

## The same file on llama.cpp

The latest comparison (0.1.5 on 2026-12-09 for Qwen4-35B-A3B and 0.1.3 on 2026-12-08 for Flash-Next, writing 3,000
tokens, against llama.cpp b12977's runs of
2026-12-05 on the same files and prompt): [results/vs-llamacpp.md](../results/vs-llamacpp.md). Qwen4-35B-A3B's
UD-IQ4_XS writes 244.37 tok/s against llama.cpp's best of 45.53 and reads 100,000 tokens at 1,219.30, Flash-Next 61.47 never waiting and 36.00 exact
against 5.28, and Flash-Next's prompt is read at 210.58 to 213.25 tok/s against 21.52. The rows below are older.

The baseline is llama.cpp build b12675, its prebuilt Vulkan release for Windows
(`results/archive/baselines.md` has the zip and its SHA-256; how to unpack it is at the end of this page).
It is the reference and the yardstick here, never a part of the engine. `L` is
`tools/llama.cpp/b12675-vulkan`. Qwen4-35B-A3B's pre-tokenizer needed a later build; its rows are
under [Qwen4-35B-A3B](#qwen4-35b-a3b).

| What | llama.cpp | Command | Record |
|---|---|---|---|
| Qwen3.8-Flash-Next, the same file, 8 of 48 layers on the GPU | **5.1 tok/s** written, 4.3 tok/s for a 64-token prompt | `$L/llama-bench.exe -m $MFLASH -ngl 8 -p 64 -n 16 -r 1` | `results/qwen.md`, "The big model on llama.cpp" |

- The llama.cpp run on the big model is one short run with one setting of `-ngl`; a longer run with
  a warm page cache may do better (`results/qwen.md`).
- The control, Qwen3.8-27B (a dense model of 13.1 GB that fits in VRAM, 31.8 tok/s on llama.cpp and
  37.9 on prose to 61.7 on code with its own drafting head), is no longer in the engine's models; its
  rows are in `results/qwen.md`, "The control", and its script in `lab/archive/`. On the small tasks
  tried, both models solved every task, so the tasks do not say which model answers better
  (`results/qwen-quality.md`). That question is open ([limits.md](limits.md)).

## A real session's numbers

A session of 110 requests in 56 minutes: Claude Code through the launch window, `qwen-lean`, effort
medium, a context of 131,072, one task in several files, with the model looking at its own page in
screenshots (`results/client.md`, "Real sessions of Claude Code on the engine", S8).

| | |
|---|---|
| written | 86,662 tokens in 2,583 s: 33.5 tok/s (a reply 20.4 to 43.0) |
| read | 41,372 prompt tokens in 497 s |
| where the written tokens' experts were | 59.5% in VRAM, 40.2% in RAM, 0.25% on the SSD; 6.1% stood in for |
| as the context filled | the first 8 requests (up to 20,500 tokens held): 40.1 tok/s, 67.1% from VRAM; the last replies (115,000 to 127,000 held): 24 to 29 tok/s, 42 to 50% from VRAM |
| a token's 29.42 ms | the layers 26.89 (of it waiting for reads 4.93), the moves 0.98, the token's rows 0.67, the logits 0.42, outside the engine 0.18 |
| thinking | 51% of the tokens written; the cap closed it in 3 of 110 replies |
| pictures | 14 screenshots of 1,008 tokens each |
| tool calls | 110: Bash 24, the file writer 12, Read 34, Edit 40; 1 failed (a path outside the working folder) |
| the context | 22 requests asked for more room than was left; Claude Code sent each again smaller |

An earlier session in the default mode, `qwen` before the head, effort low and then high, context 32,768: 32 requests, 53,091
tokens written in 1,616 s, 32.9 tok/s; 58.9% of the picks from VRAM, 40.9% from RAM, 0.15% from the
SSD, 5.2% stood in for (`results/client.md`, the same section, S4).

One job in the Keyhole app (one HTML file of about 600 lines), effort medium, a context of 131,072,
one run a mode (`results/client.md`, "One job on every Qwen mode, in the app"):

| | `qwen` | `qwen-lean` | `qwen-exact` | `qwen-q8` |
|---|---|---|---|---|
| the job | done in 424 s, 13 requests | stopped after 798 s, 19 requests, not done | done in 1,066 s, 17 requests | cut off in its third request, at a reset of the GPU's driver |
| written | 13,258 tokens at 35.4 tok/s | 23,855 at 36.6 | 21,282 at 22.5 | 2,427 at 8.2 |

How long the job took followed the tokens written more than the speed of a token.

## Qwen4-35B-A3B

Flash-Next's architecture with 40 layers of 256 experts and 35 billion weights ([qwen4-35b.md](qwen4-35b.md)).
Its files are in `results/models.md`. `MQ4` is the 8-bit file's first part, `MQ4E` the file made on this
PC from it with its experts in IQ4_NL, `HEAD4Q` the drafting head in 4 bits, `HEAD4` the 8-bit head,
`MU4`, `MU5` and `MUX` unsloth's files (`results/README.md`, `results/quants.md`); `C4` is
`results/cache/qwen4-35b`. The warm-up file is the tracked `engine/fixtures/qwen4-35b-warm-wiki-1200.bin`.
Speeds are one run each unless a line says more, and the replies are the most likely token each time.

**The gate.** Each file is held against the lab's 32-bit reference of its own weights, `lab/qwen4.py`
([CONTRIBUTING.md](../CONTRIBUTING.md), "The gates"):

| File | Result | Command | Record |
|---|---|---|---|
| the 8-bit file | all 1,840 picks of 8 the lab's, the same most likely token at 46 of 46, KL −1.2e-9, hash `c01cb1a95f03ab1d` at every batch size (`--batch 2` to `8` and `46`) | `$E verify $MQ4 $C4/warm-wiki-300.bin $C4/model-check-prose.bin --vram-gb 9 --still [--batch N]` | `results/qwen4-35b.md`, "The gate" |
| the 4-bit-experts file | all 1,840 picks, 46 of 46, KL 1.3e-9, `7b1ae35bde8da98a`; the same with `KEYHOLE_SIMD=avx2` | `$E verify $MQ4E $C4/warm-wiki-300.bin $C4/iq4/model-check-prose.bin --vram-gb 9 --still` | `results/qwen4-35b.md`, "The experts in 4 bits"; `results/avx2.md` |
| unsloth's UD-Q4_K_M, UD-Q5_K_M, UD-IQ4_XS | all 1,840 picks each, KL about 1e-9, `60a33d67c58763ac`, `bca5f6ec7b18dfa3`, `ccedd55e2892fec9` | `$E verify $MU4 $C4/warm-wiki-300.bin $CQ/q4km/model-check-prose.bin --vram-gb 9 --still` (`$MU5` with `q5km`, `$MUX` with `iq4xs`) | `results/quants.md`, "The gate" |
| unsloth's UD-Q4_K_XL, UD-Q5_K_XL, UD-Q6_K_XL | all 1,840 picks each, KL 3.2e-11, 1.9e-9 and 6.9e-10, `381635b3faf68f69`, `5cf04e8ebdc5db2d`, `0327825f23a1ce3d`; each the same with `KEYHOLE_SIMD=avx2` | the same with `q4kxl`, `q5kxl`, `q6kxl` | `results/quants.md`, "The XL files, and every file like for like"; "The AVX2 path" |

**Speed on one prompt.** `KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 [SWITCHES] $E run FILE
$F/qwen4-35b-warm-wiki-1200.bin PROMPT --tokens N --ctx CTX --ram-gb RAM [--head HEAD]`, with `F` as above,
`PROMPT` the code prompt (`$F/qwen-code-prompt.bin`, 1,354 tokens) or the session-like prompt
(`$C/qwen-keep/chat.bin`, 10,000 tokens, not tracked):

| What | Result | Settings | Record |
|---|---|---|---|
| The 8-bit file, exact, the code prompt, 250 tokens | **71.6, 72.4, 71.9 tok/s** without the head, **80.2, 80.3, 77.8** with it (the 8-bit head) | `MQ4`, `--ctx 32768 --ram-gb 24` | `results/qwen4-35b.md`, "Speeds" |
| The 8-bit word, 600 tokens, with the head | **103.73 tok/s** after the code prompt, **81.36** after the session-like prompt (`4d5c1ad`) | `KEYHOLE_WARM=64 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1`, `--ctx 65536 --ram-gb 24` | `results/qwen4-35b.md`, "After the ninth kernel pass and drafts copied from the context" |
| The 4-bit-experts word (`qwen4-35b-q4`), 600 tokens, with the 4-bit head | **131.12 tok/s** after the code prompt, **109.73** after the session-like prompt (`4d5c1ad`); **142.25 and 142.49** after the code prompt on 2026-12-05 | `MQ4E`, `KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1`, `--head $HEAD4Q --ram-gb 16`, `--ctx 65536` (`--ctx 32768` for the 142 figures) | `results/qwen4-35b.md`, the same section; `results/avx2.md`, "Speed on the reference PC" |
| The same word, a file written again, an edit's old lines | **267.94** and **255.04 tok/s** (drafts copied from the context) | `engine/fixtures/qwen4-35b-copy-again.bin` and `qwen4-35b-copy-edit.bin` as the prompt | `results/qwen4-35b.md`, the same section |
| A scripted Claude Code session on that word, 1,018 tokens written | **164.2 and 164.7 tok/s** on `4963b5f` (2026-12-06; 162.1 and 161.3 on `97ceee3` in the same job); 154.2 (6.48 ms a token) on `4d5c1ad`; 123.8 on `9a12c15` the night before | `python -I lab/session.py session ENGINE OUT MQ4E WARM --ctx 32768 --ram-gb 16 --head HEAD4Q`, with the word's variables | `results/qwen4-35b.md`, the same section and "A second round on reading and writing" |
| The same word, the session-like prompt read, then 600 tokens drawn, each build writing one kept reply | read at **1,028.95, 1,029.94 and 1,026.11 tok/s**, written at **109.81, 109.66 and 109.97** on `4963b5f` (2026-12-06); 846.67 and 845.24, 106.99 and 107.48 on `97ceee3`; 767.73 and 102.44 on `1563cf3` (0.1.1's engine); in two jobs, the builds in turn | the word's, `--ctx 65536`, `--temperature 1 --top-p 0.95 --top-k 20 --seed 1 --follow KEPT.bin` | `results/qwen4-35b.md`, "A second round on reading and writing" |
| The same word, a prompt of 100,000 tokens, 2 tokens written | read at **992.00 tok/s** (100.8 s) on `4963b5f`, 814.36 on `97ceee3` | the word's, `--ctx 131072`, the most likely token | the same |
| The uncensored copy in the same layout, 600 tokens after the code prompt | **138.48 and 139.93 tok/s** (stock file 129.37 in the same sitting, another reply) | as the 4-bit-experts word, `--ctx 65536` | `results/qwen4-35b.md`, "An uncensored copy" |

**Every file, like for like** (each writes the IQ4_NL-experts file's own kept code reply, with the head
and the 4-bit word's settings, in one sitting; the figure is tok/s
written, `results/quants.md`, "The CPU's experts of several inputs, and an AVX2 path"):

| File | Written, tok/s | Experts in VRAM | Mean KL from the 8-bit file on the code reply |
|---|---|---|---|
| IQ4_NL experts (`MQ4E`) | 133.87 | 5,558 | 1.37e-2 |
| UD-IQ4_XS | 134.91 | 6,024 | 1.77e-2 |
| UD-Q4_K_M | 118.21 | 4,276 | 1.20e-2 |
| UD-Q4_K_XL | 119.24 | 4,328 | 9.44e-3 |
| UD-Q5_K_M | 114.99 | 4,355 | 5.90e-3 |
| UD-Q5_K_XL | 106.47 | 3,811 | 4.70e-3 |
| UD-Q6_K_XL | 103.76 | 3,810 | 5.38e-3 |

The command: `KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536
KEYHOLE_TABLE=1 $E run FILE $F/qwen4-35b-warm-wiki-1200.bin PROMPT --tokens 600 --ctx 32768 --ram-gb 16
--batch 1024 --head $HEAD4Q --follow KEPT.bin`, `KEPT.bin` being the IQ4_NL file's reply (`--save`). The
KL is from the 8-bit file's kept reply (`run --save`, then `run --follow`, 250 tokens after the code
prompt: `results/quants.md`, "How far from the 8-bit file", and the XL files' section).

**Long contexts.** The 4-bit-experts file with its head, a prompt of the first 120,000 tokens of this
repository's text, a context of 131,072, 250 tokens written: 32-bit keys and values **80.06 tok/s**,
16-bit **89.47**, the same most likely token at 237 of 249 (95.2%), KL 8.31e-3
(`results/qwen4-35b.md`, "16-bit keys and values at 120,000 positions"; the app sets
`KEYHOLE_KV16=1` past 131,072 positions, where 32 bits do not fit). A real session of Claude Code at a
context of 262,144 with 16-bit keys (262 requests, 269,694 tokens written): **119.43 tok/s**, 130.60
under a prompt of 16k tokens and 115.22 from 100k, 108.6 for the 42 requests with 200,000 tokens or more;
what separates them is the experts the keys push out of VRAM (`results/qwen4-35b.md`, "What a long
context costs a token"). Keeping old keys in RAM instead was exact and gained nothing on balance:
`docs/negative-results.md`, "A long context's old keys and values in RAM". An earlier session on this
word at a context of 32,768: 20 requests, 31,096 tokens, **115.84 tok/s**, 2.00 tokens a pass, 85% of
drafts kept (`results/qwen4-35b.md`, "A session on the 4-bit word").

**On a processor without AVX-512.** The CPU's kernels on AVX2 give the AVX-512 kernels' bits (every gate
above prints the same hash) and write 3 to 5% slower on the reference PC with the path forced:
**136.07 and 134.02 tok/s** for 142.25 and 142.49 on the 4-bit-experts word, and **61.79** for 63.69 on
Flash-Next's default mode with its head (`KEYHOLE_SIMD=avx2`; `results/avx2.md`). A processor without
AVX-512 was not tried.

**llama.cpp on the same file and prompt** (the 8-bit file, `-fitt 1024`, the code prompt's 1,354 tokens,
250 written at temperature 0): b12675 with `--override-kv tokenizer.ggml.pre=str:qwen35` **14.9 tok/s**
written, b12977 **13.8**, and with its drafting head (`--spec-type draft-mtp`) **19.0**; the engine on
the same prompt wrote 72 tok/s exact and 78 to 80 with the head (`results/qwen4-35b.md`, "On llama.cpp").

## How to repeat one

**On a fresh clone, with the model downloaded.** After [setup.md](setup.md), steps 1 to 5. The
prompt and the warm-up files are tracked fixtures:

```
E=engine/target/release/keyhole-engine.exe
MFLASH=models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf
F=engine/fixtures
$E tokcheck $MFLASH $F/qwen-texts.bin                         # every text of the fixture (329 of 329) cut into tokens as llama.cpp cuts them (the record's fixture had 237)
$E servecheck $MFLASH $F/qwen-requests.json $F/qwen-requests.bin   # 27 of 27 requests rendered as llama.cpp renders them
KEYHOLE_TIMES=1 $E run $MFLASH $F/qwen-warm-wiki-1200.bin $F/qwen-code-prompt.bin --tokens 200 --ctx 32768 --batch 1024 --ram-gb 24 --no-wait 0   # the short code reply, never waiting, without the head: 42 to 44 tok/s when this was recorded (now.md has the figure of the day)
KEYHOLE_TIMES=1 $E run $MFLASH $F/qwen-warm-wiki-1200.bin $F/qwen-code-prompt.bin --tokens 250 --ctx 32768 --ram-gb 24              # the same prompt, exact: 22.8 to 23.5 tok/s here
```

(`results/qwen.md`, "The text side" and "A token outside the drive"; `results/qwen-kernels.md`,
the third pass.) The code prompt is the 1,354 tokens of the first 4,200 bytes of an earlier
`engine/src/tiers.rs`. Compare the experts in VRAM, the shares of picks by tier and the GPU's clock
that `KEYHOLE_TIMES=1` prints before the tok/s: never waiting, a run with other experts in VRAM
writes another text, and the text moves the tok/s.

**Your own session's speed.** Work in a session started by the Keyhole app, `launch.cmd` or
`code.sh`, then sum the server's lines of record:

```
grep ^msg_ results/cache/code.log            # a line a request: prompt tokens, kept, run in s, written in s, finish_reason
awk 'match($0, /; [0-9]+ written in [0-9.]+ s/) { split(substr($0, RSTART + 2, RLENGTH - 2), f, " "); w += f[1]; s += f[4] } END { printf "%d tokens in %.0f s = %.1f tok/s\n", w, s, w / s }' results/cache/code.log
pwsh -File status.ps1 -Check                # the status window's lines as text
```

(`results/client.md`, "Real sessions of Claude Code on the engine", has the `awk` line; `docs/setup.md`, "The first
minute".) The log holds counts and seconds, never what was said.

**llama.cpp on the same file.** Download `llama-b12675-bin-win-vulkan-x64.zip` from llama.cpp's
release b12675 on GitHub, check its SHA-256 against `results/archive/baselines.md`, unpack it into
`tools/llama.cpp/b12675-vulkan`, then run the first `llama-bench` line of the table above. It took
62 s in all on the reference PC.

What a speed run can and cannot tell, and why the GPU's clock is read before the tok/s:
`results/qwen-kernels.md`, "What a token that never waits still waits for".
