# Qwen3.8-Flash-Next from its 8-bit file

**Status:** The model run from its 8-bit file (2026-11-27): what the engine needed, its gate, its memory and speed, and how far the 4-bit file's output is from it on two kept replies. [qwen-mixed.md](qwen-mixed.md) goes on from here and traces that distance to the always-used tensors. Numbers of the day: [now.md](now.md).

2026-11-27. The engine runs ggml-org's file of Qwen3.8-Flash-Next whose experts are in 4 bits
(IQ4_NL). The same repository has a file of the same model with them in 8 bits (Q8_0). Whether
the 4 bits cost the model anything was never measured: there was no other file to compare with.
This record says what differs between the two files, what the engine needed to run the second one
exactly, its gate, what memory holds of it, how fast exact mode writes with it, and how far the
4-bit file's output is from the 8-bit file's on the two kept replies.

`MAIN`, `C`, `E`, `PYCPU`, `MFLASH`, `WARMQ` as in `results/README.md`; and

```
MQ8=$MAIN/models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-Q8_0-00001-of-00002.gguf   # 162.6 GB in two shards; name either
```

## The finding: the 4 bits move the output further than the engine's modes do

Three distances, all measured on the same two kept replies, 250 tokens each written by the 4-bit
file in exact mode: code after a 1,354-token code prompt, and prose after a 46-token one. The
second run reads those tokens and predicts again (teacher-forced), and is compared position by
position over the 249 after the first.

| | what is compared | the same most likely token: code; prose | KL: code; prose |
|---|---|---|---|
| **the 4-bit file against the 8-bit file** | both exact; the 8-bit file's predictions against the 4-bit file's | 234 of 249 (94.0%); 226 of 249 (90.8%) | 8.04e-2; 3.74e-2 |
| never waiting (`qwen`) against exact | both on the 4-bit file | 240 to 244 of 249; 233 of 249 | 1.5e-2; 2.7e-2 |
| the lighter weights of `qwen-lean`, under exact routing | both on the 4-bit file | 241 of 249; 241 of 249 | 1.37e-2; 7.48e-3 |

(The first row is this record, "How far the 4-bit file is from the 8-bit"; the other two are from
`docs/modes.md`, `results/qwen-kernels.md` and `results/qwen-lossy.md`. KL is KL(4-bit exact ‖
the other) on average; the other way round the first row is 7.92e-2 and 3.77e-2. For scale,
llama.cpp's 8-bit rounding of activations was 4.4e-2 to 4.9e-2 from the exact model on other texts
of 400 tokens, with another most likely token at 6 to 8% of positions: `results/qwen-lossy.md`.)

The 8-bit file picks another most likely token at 6.0% of the code reply's positions and 9.2% of
the prose reply's. Most of those are not near ties: at 9 of the 15 on code and 10 of the 23 on
prose, the 8-bit file's first token leads its second by more than 0.3 nats.

**What this does not show.** It is a distance between two outputs, not a quality. No task was
answered or scored with either file for this record, and a distance says nothing about which
file answers better. The 8-bit file is Q8_0 itself, not the model's own weights: how far it is
from those was not measured. Two texts, one run each.

## In short

1. **The 8-bit file is the 4-bit file with every IQ4_NL tensor in Q8_0**: the experts and five
   small tensors. Everything else is the same, the n-gram table's Q4_0 included. It is 162.6 GB,
   and an expert takes 5,222,400 bytes where the 4-bit file's takes 2,764,800.
2. **The engine runs it exactly.** Against the lab's 32-bit reference on this file, the gate's 46
   tokens give all 2,208 picks the same and a KL of 1.0e-9. The hash is `c275fb8359f772a7`,
   with 1,723 experts in VRAM, a token at a time and as one batch alike. The 4-bit file's gates
   give their values of record on the same build.
3. **Exact mode on it writes at about half the 4-bit file's speed**, measured in the same hour:
   the kept code reply at 11.3 tok/s for 21.6, the prose reply at 9.4 for 19.0, and the code
   prompt read at 87 tok/s for 132. The drive decides that. VRAM and RAM hold about half as
   many experts, so a written token reads 57 to 70 experts of 5.2 MB from the SSD, where the
   4-bit file reads 20 to 22 of 2.8 MB. In the chat window the replies came at 7.5 to 8.6 tok/s.
4. **The 4-bit file's output is further from the 8-bit file's than any of the engine's modes is
   from the 4-bit file's own exact output.** On the kept code reply the most likely token is the
   same at 234 of 249 positions, with a KL of 8.0e-2; on the prose reply at 226 of 249, with
   3.7e-2. Never waiting is 1.5e-2 and 2.7e-2 from the 4-bit exact output on the same two
   replies. Most of the differing positions are not near ties. What this costs in answers was
   not measured.
5. **`qwen-q8` starts it** (`chat.sh`, the launch window, the Keyhole app): exact, without the
   head, with the vision file.

## The two files

Both first shards are 10,945,568 bytes of settings, tokenizer and chat template and hold no
tensor; their 67 keys are the same but for `general.file_type` (7, Q8_0, against 25, IQ4_NL). The
second shards hold the same 1,056 tensors in the same order, with these types:

| tensors | the 4-bit file | the 8-bit file |
|---|---|---|
| the routed experts' gate, up and down (`blk.N.ffn_*_exps`, 144 tensors) | IQ4_NL, 67.95 GB: 2,764,800 bytes an expert | Q8_0, 128.35 GB: 5,222,400 bytes an expert |
| the second mixer's `hc_ffn_down_inject` and `hc_ffn_up` (48 each), the output mixer's `output_hc_down` and `output_hc_up`, the n-gram layer's `ple_key` and `ple_value` | IQ4_NL, 0.200 GB | Q8_0, 0.378 GB |
| the n-gram table `per_layer_token_embd` | Q4_0, 28.80 GB | Q4_0, the same |
| every other tensor (the projections, the shared experts, the embedding and the output matrix in Q8_0; norms and routers in F32; the indexer in BF16) | 5.09 GB | the same |

How that is known without reading the 8-bit file's tensors: laid out as GGUF lays out data (each
tensor at a multiple of 32 bytes after the same header), the 4-bit file's table with every IQ4_NL
tensor in Q8_0 and every other tensor as it is comes to 162,613,866,816 bytes. The 8-bit shard is
162,613,871,424: 4,608 bytes more, the same 4,608 by which the 4-bit shard (102,037,963,584)
exceeds its own table read the same way (102,037,958,976). With the n-gram table in Q8_0 as well
the total would be 188.2 GB. So the fixed weights in VRAM are 0.18 GB more, and an expert is 1.89
times the bytes.

## What the engine needed

The engine took an expert's format from the file already (`store.rs`), and every size from the
expert's bytes (`Store::expert_bytes`): the hot set, the slots shared with the keys and values,
the moves, the scratch of a long batch, the lent rows of `KEYHOLE_LEND`. What was written for
IQ4_NL alone:

- **The CPU's products** (`mxfp4.rs`): `Format::Q8`, a block of an fp16 scale and 32 signed bytes;
  its product as a plain loop and with AVX-512 for up to eight inputs at once, in the 4-bit
  kernel's order of operations, so that a batch's expert gives each input the bits of a step's.
- **The GPU's** (`kernels.rs`, `qwen4_kernels.rs`): the VRAM experts' two kernels and a long
  batch's by-expert kernel for Q8_0, made from the IQ4_NL ones by changing their reads only (a
  word is four weights where IQ4_NL's is eight). The IQ4_NL kernels' sources are as they were,
  byte for byte.
- **The five other tensors** that are IQ4_NL in one file and Q8_0 in the other take the product
  of the type the file has (`qwen4.rs`).
- **Packing** splits a block by its format's size (`Format::body`), where 16 was written.
- `--small-ram` (RAM's experts in 3 bits) is of the 4-bit formats and refuses an 8-bit file.

The head that drafts further tokens read its own experts at the size of the model's: with the
8-bit file it would have read the wrong bytes. It now reads them at its own size (Q4_0), but it
was not run with the 8-bit file, and `qwen-q8` runs without it. The vision encoder reads only its
own file and feeds the text model rows of its width: it serves both files as it is.

```
cargo test --release --offline --manifest-path engine/Cargo.toml     # 113: one more than without the change, the VRAM experts' kernels of both formats against the CPU's experts
```

## The gate

The 4-bit file's gate, made for this file: the lab's pass of the same 46 tokens of prose, and the
engine held against it with the hot set pinned and still. The lab reads every tensor's type from
the file's table (`lab/qwen4.py`, `decode`), so it needed no change.

```
$PYCPU -I lab/qwen4.py expert-check $MQ8 $C/q8-file/expert-check-q8.bin               # layer 5, expert 7
$E check $MQ8 $C/q8-file/expert-check-q8.bin
$E kernels $MQ8
$PYCPU -I lab/qwen4.py run $MQ8 engine/fixtures/qwen-ref-prose-tokens.json $C/q8-file/prose-exact 150
$PYCPU -I lab/qwen4.py model-check $C/q8-file/prose-exact $C/q8-file/model-check-q8.bin
$E verify $MQ8 $C/qwen-engine/warm-wiki-300.bin $C/q8-file/model-check-q8.bin --vram-gb 9 --still [--batch 46]
```

| the check | result |
|---|---|
| one expert against the lab's | off by 6.67e-7 of the largest output (the 4-bit file's: 7.85e-7) |
| the GPU's Q8_0 experts against the CPU's (`kernels`) | off by 4.8e-7; ten experts a run in 68 us (the CPU: 654 us; with 8 inputs each, 1,487 us) |
| the lab's pass | one rig job: 48 layers in 41 s, 35.6 GB read; the check file is 90,955,088 bytes |
| 46 tokens against the lab's reference, a token at a time | all 2,208 picks of 10 experts the same; KL 1.0e-9; the same top token at 46 of 46; h′ within 5.8e-6 of its size, h within 8.4e-6 |
| the same as one batch of 46 | the same numbers, to the bit |
| the hash, and the load it holds for | `c275fb8359f772a7`; 1,723 experts in VRAM (`--vram-gb 9` pins 9e9 / 5,222,400 of them), room for 3,820 in RAM |
| `tokcheck`, `servecheck` on this file | 329 of 329 texts, 27 of 27 requests: its tokenizer and chat template are the 4-bit file's |

The 4-bit file's gate is off by up to 2.7e-6 in h′ for this file's 5.8e-6. The reference and
the engine add in different orders, and the larger difference is that order in more bytes of
weights; the picks and the KL are what the gate holds.

## The 4-bit file's gates on the same build

The change leaves the 4-bit file's kernels as they were and chooses its products as before; its
gates give their values of record (one rig job each pair, `results/README.md`'s commands):

| gate | this build |
|---|---|
| `verify $MFLASH ... model-check-qwen.bin --vram-gb 9 --still` | 3,255 experts in VRAM; all 2,208 picks the same, KL 1.3e-9, 46 of 46 top tokens; `f6619eb5c28cdb77` |
| the budget-of-8 file, `--top-k 8 --still` | all 2,352 picks, 49 of 49; `0887f49479e0968f` |
| `back ... --vram-gb 9 --still --batch 4 --tokens 8 --at 40` | the same bits at 9 of 9 rows; `2ccb92608d152a86` |
| `servecheck`, this model and gpt-oss-20b | 27 of 27 requests; 19 of 19 |
| gpt-oss-20b's `verify ... --ram-gb 1` (its MXFP4 experts packed for VRAM by the same code) | all 3,840 picks, KL 2.4e-7; `c1c4771a51453915` |
| `cargo test` | 113 passed |

## What memory holds

An 8-bit expert is 1.89 times a 4-bit one, so the same VRAM and the same 24 GB of RAM hold about
half as many. The load lines of the runs below, at the launchers' settings (context 32,768,
24 GB of RAM; one run each):

| the load | the 8-bit file | the 4-bit file, the same hour |
|---|---|---|
| for the code reply (batches of up to 1,354) | 21.6 s: 1,715 experts in VRAM, room for 4,584 in RAM (locked) | 25.0 s: 3,310 and 8,642 |
| for the prose reply (batches of up to 46) | 18.7 s: 1,876 and 4,584 | 23.6 s: 3,629 and 8,642 |
| served to the chat window (`code.sh`, batches of up to 1,024) | 19.6 s: 1,761 and 4,584; the window ready after 22.1 s | |

In the same runs a VRAM expert took the GPU 11.4 to 12.3 us where a 4-bit one took 5.2 to 5.6,
and a RAM expert took the CPU 86.4 to 87.8 us where a 4-bit one took 43.5 to 44.2: both in
proportion to the bytes.

## How fast exact mode writes

The two kept replies, written exactly by each file in turn in one hour, with the drive quiet
(one rig job each run):

```
KEYHOLE_TIMES=1 $E run $MQ8 $WARMQ $C/qwen-engine/code.bin --ctx 32768 --ram-gb 24 --follow $C/qwen-engine/lead-exact-code-250.bin --save $C/q8-file/q8-follow-code.bin
KEYHOLE_TIMES=1 $E run $MQ8 $WARMQ $C/qwen-ref/prose-tokens.bin --ctx 32768 --ram-gb 24 --follow $C/qwen-engine/lead-exact-prose-250.bin --save $C/q8-file/q8-follow-prose.bin
(the 4-bit file: the same with $MFLASH and no --save)
```

| exact, 250 tokens written | the 8-bit file | the 4-bit file |
|---|---|---|
| the code reply | **11.26 tok/s** | 21.59 tok/s |
| its prompt, 1,354 tokens in one batch | 86.97 tok/s | 131.56 tok/s |
| the prose reply | **9.36 tok/s** | 19.00 tok/s |
| experts a written token reads from the SSD: code; prose | 57.3; 70.0 | 20.3; 21.9 |
| ms a token, the GPU and hand-offs, the SSD, the CPU's experts: code | 12.6, 55.1, 20.2 | 12.9, 24.5, 8.3 |
| the same: prose | 11.4, 64.2, 30.5 | 11.3, 26.5, 14.1 |

So the drive decides it. The GPU's part is the same. A token reads 2.8 to 3.2 times as many
experts from the SSD, each of 1.89 times the bytes, and waits 2.2 to 2.4 times as long for them
(55 and 64 ms for 25 and 27); the CPU's experts take 2.2 to 2.4 times as long too. (A replay of recorded routing through the store's rules at
the 8-bit sizes, `lab/qkeep.py`'s `engine`, had predicted 54.9 reads a token for the code reply's
first 250 tokens; the engine read 57.3.)

**Served, in the chat window** (below, "The chat window on it"): the model's replies, drawn as the
server draws (temperature 1), were written at 7.5, 7.7 and 8.6 tok/s; the first request, 1,519
tokens of system text, tools and the question, was read in 33.3 s (45.6 tok/s), and each next one
read its 36 or 37 new tokens in 2.8 s. What to expect: about 8 tok/s written, so a reply of 300
tokens in about 40 s and 20,000 written tokens in about 40 minutes, plus what the prompts read: a
first request about 35 s, a short tail about 3 s, a long tool result at 45 to 90 tok/s. The
4-bit file in exact mode writes a session at 18.6 to 22.6 tok/s (`docs/modes.md`).

## How far the 4-bit file is from the 8-bit

The same two runs of the 8-bit file, against the 4-bit file's kept runs, as `run --follow` says it
(KL(4-bit ‖ 8-bit) at each position but the first), and both ways from the two kept files
(`--save` keeps the 8-bit file's predictions on the same tokens; a short script over the two):

| the kept reply | the same most likely token | KL(4-bit ‖ 8-bit), mean and largest | KL(8-bit ‖ 4-bit) | where the top token differs, the 8-bit file's first token leads its second by more than 0.3 nats |
|---|---|---|---|---|
| code, after 1,354 tokens | 234 of 249 (94.0%) | 8.04e-2, 2.83 | 7.92e-2, 2.95 | 9 of 15 positions |
| prose, after 46 tokens | 226 of 249 (90.8%) | 3.74e-2, 1.30 | 3.77e-2, 1.67 | 10 of 23 |

The 4-bit file's own run of the same, as a check on the kept files: 249 of 249 and KL 5.38e-12
(code), 249 of 249 and 6.37e-13 (prose): they are what this build computes. "The finding", at the
top, sets these beside the engine's modes.

## The chat window on it

`chat/e2e.mjs` with the server's flags that `qwen-q8` gives (`code.sh`'s chat branch, effort
medium, the server's own sampling), its tasks in three rig jobs in one scratch folder:

```
node chat/e2e.mjs --tasks write --scratch DIR --seconds 155 -- $MQ8 $WARMQ --ctx 32768 --ram-gb 24 --vision $MAIN/models/Qwen3.8-Flash-Next-GGUF/mmproj-Qwen3.8-Flash-Next-Q8_0.gguf
(then --tasks edit,read, and --tasks read, with the same --scratch DIR)
```

| task | result | its requests |
|---|---|---|
| write: a file in two calls of the Write tool | ok in 82.1 s | 3: the first prompt of 1,519 tokens read in 33.3 s (45.6 tok/s), then 37 and 36 new tokens in 2.8 s each; 155, 104 and 75 tokens written at 7.5, 7.7 and 8.6 tok/s |
| edit: the heading changed with the Edit tool | ok in 120.2 s | 5 (it also asked to run a shell command, which the test's rule denied, and went on without it); written at 6.5 to 8.4 tok/s |
| read: a word from a file | ran out of the job's time after the edit; alone, ok in 45.9 s | 2: 1,487 tokens read in 30.6 s, then 25 in 1.9 s; written at 8.0 and 8.9 tok/s |

Each job's load: 19.1 to 19.7 s, 1,759 to 1,761 experts in VRAM, room for 4,584 in RAM (locked);
the window was ready after 21.7 to 22.5 s.

## Starting it

The launchers' word `qwen-q8` (`chat.sh`): the 8-bit file, exact (no `--no-wait`), without the
head, 24 GB of RAM, a context of 32,768 unless `KEYHOLE_CTX` says more, and the vision file when
served. `bash chat.sh models` lists it, so the launch window and the Keyhole app offer it, marked
experimental; without the 8-bit file it stops at once with `qwen-q8 needs the model's 8-bit file,
both parts, in models/Qwen3.8-Flash-Next-GGUF (docs/setup.md)`.

```
KEYHOLE_CLIENT=chat bash code.sh qwen-q8      # the chat window on it (what the launch window starts for Chat)
bash code.sh qwen-q8                          # Claude Code on it
bash chat.sh qwen-q8                          # a chat in the terminal
KEYHOLE_DRY=1 KEYHOLE_COMMAND=code.sh bash chat.sh qwen-q8    # what it runs, without running it:
#   ... code.sh models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-Q8_0-00001-of-00002.gguf WARM --ctx 32768 --ram-gb 24 --vision models/Qwen3.8-Flash-Next-GGUF/mmproj-Qwen3.8-Flash-Next-Q8_0.gguf
```

`code.sh` gives it what it gives every file of this model (effort medium, the shed of a long
history), by the file's name.

## Not tested

- **Quality.** No task was answered or scored with the 8-bit file; the distances above are on two
  texts of 250 tokens, one run each, teacher-forced on the 4-bit file's tokens. The 8-bit file
  writing its own text was not compared with anything.
- `qwen-q8` at a context above 32,768 (`KEYHOLE_CTX`), and with the switch `KEYHOLE_LEND` (the
  batch's rows lent to experts): the lent rows lay out by the store's expert size, and an 8-bit
  expert is a whole number of pages (1,275) as their layout asks, but no run was made.
- The head with the 8-bit file: it now reads its own experts at their own size, but it was not
  run; `qwen-q8` leaves it out.
- Never waiting (`--no-wait 0`) on the 8-bit file; a session of Claude Code on it; a picture (the
  chat window's run served it with the vision file, and no picture was sent).
- `verify --batch 2` to `8` on the 8-bit file (a token at a time and `--batch 46` give the same hash).
- The original weights: how far the 8-bit file is from them.
- No control was run.
