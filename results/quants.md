# unsloth's GGUF files of Qwen4-35B-A3B on the engine: the gate, the distance from the 8-bit file, the speeds

**Status:** measured on 2026-12-05, one rig job at a time on the PC of `rig.json`. The engine runs
the three files below exactly, and the three XL files of the last section, each against the lab's
f32 reference of its own weights; the files the engine ran before keep their gates' hashes. The
speeds are single runs of each file; no control was run. The last two sections' speeds are like
for like (every file writing the same tokens) and supersede the comparison of "Speeds"; the last
section's, of a later sitting, supersede the one before it.
[docs/quants.md](../docs/quants.md) says what the files hold and how the engine reads them.

Variables as in [README.md](README.md), and:

```
U=$MAIN/models/Qwen4-35B-A3B-UD-GGUF
MU4=$U/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
MU5=$U/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf
MUX=$U/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
MQ4E=$MAIN/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002.gguf   # results/qwen4-35b.md, "The experts in 4 bits"
HEAD4Q=$MAIN/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf                           # the head's 4-bit copy, the same
CQ=$C/quants
```

## The files

`unsloth/Qwen4-35B-A3B-GGUF` at revision `85a51187d937d87d799be9a10fa30732ee31432c`, the hub's
SHA-256 of each file checked at the download:

| file | bytes | SHA-256 |
|---|---|---|
| `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` | 23,664,328,800 | `e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76` |
| `Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf` | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| `Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf` | 27,017,822,816 | `413a0f1842e227860408ab126e40f484a9651b46710dc0d08f4383e8c5112d6e` |
| `Qwen4-35B-A3B-UD-Q5_K_M-00002-of-00002.gguf` | 15,360,344,256 | `936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e` |
| `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` | 20,516,282,464 | `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c` |
| `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` | the UD-Q4_K_M file's second part, byte for byte | |

Each second part is the n-gram table alone (`per_layer_token_embd`, IQ4_NL in UD-Q4_K_M and
UD-IQ4_XS, Q5_1 in UD-Q5_K_M). What each first part holds, by the headers (block 40 is the drafting
layer, which the engine takes from the head's own file):

| | UD-Q4_K_M | UD-Q5_K_M | UD-IQ4_XS |
|---|---|---|---|
| experts' gate and up | IQ4_XS in layers 0 to 7, Q4_K in 8 to 31, Q5_K in 32 to 39 | Q5_K | IQ4_XS |
| experts' down | Q5_K in layers 0 to 31, Q6_K in 32 to 39 | Q6_K | Q4_K |
| an expert | 1,835,008, 1,900,544 and 2,301,952 bytes by layer | 2,301,952 | 1,703,936 |
| attn_qkv_gate | Q8_0 | Q6_K | Q5_K |
| hc_attn_up, hc_ffn_up | Q8_0 | Q8_0 | Q6_K |
| output | Q8_0 | Q8_0 | Q6_K |
| token_embd | Q5_K | Q5_K | Q5_K |
| ple_key, ple_value | BF16 | BF16 | BF16 |
| every other matrix | Q8_0, as the 8-bit file | the same | the same |

(The 8-bit file's expert is 3,342,336 bytes, the IQ4_NL-experts file's 1,769,472.)

## The decoders against the lab and against the 8-bit file

The two new packings, Q5_K and IQ4_XS, are decode steps on the K-quant kernels' skeletons
(`engine/src/kquants.rs`, `kquant_kernels.rs`) and numpy transliterations of ggml-quants.c in
`lab/kquants.py`; Q5_1 (the 5-bit file's n-gram rows) is `cpu::q5_1_row` and a branch of
`lab/qwen4.py`'s `decode`. Each weight is ggml's f32 value, exactly.

```
$PYCPU -I lab/kquants.py fixture $MU4 $CQ/q4km/fixture.bin          # and $MUX $CQ/iq4xs/fixture.bin
KEYHOLE_KQ_FIXTURE=$CQ/q4km/fixture.bin cargo test --release --offline --manifest-path engine/Cargo.toml kquant -- --nocapture
$PYCPU -I lab/qquants.py $MU4 $MQ4                                   # and $MU5, $MUX
```

- **Against the lab, to the bit**: the fixtures' real rows of every packing (UD-Q4_K_M: 10
  matrices, 384 rows; UD-IQ4_XS: 10, 336), the engine's weights the lab's bits; the CPU's fast
  kernel its scalar reference's bits; the GPU's step product within 1e-5 of the CPU's and of the
  lab's f64 product. The CPU's product is 0.7e-8 to 2.4e-8 of its row's sum of |w x| from the f64
  one, for each packing alike. `fixture.bin`: 2,685,852 bytes, `229a8c63...`; and 2,240,124,
  `d73ac11b...`.
- **Against the 8-bit file's weights** (`lab/qquants.py`, a reading of the same weights through
  Q8_0's decoder, which is not theirs): each tensor decoded from either file is the same matrix
  within the coarser packing's rounding, |a - b| / |b|: Q6_K 0.019 to 0.028, Q5_K 0.037 to 0.042,
  Q5_1 0.038, Q4_K 0.076 to 0.080, IQ4_XS 0.085 to 0.086, IQ4_NL 0.076, BF16 0.005. The largest block of 32
  is at most 0.45 of its row's size off, 0.16 of its own; a misread scale or code bit would put
  whole blocks far off. Left out of the blocks: 11 of the embedding's 512 rows compared, the
  reserved tokens at the vocabulary's end, some 1e-6 a weight, where Q5_K's fp16 d rounds to 0.

## The gate

The lab's reference over each file's own weights, the 46-token prose prompt of Flash-Next's gate
(a rig job each: 71, 93 and 69 s), then the engine against it:

```
$PYCPU -I lab/qwen4.py run $MU4 engine/fixtures/qwen-ref-prose-tokens.json STATE 160
$PYCPU -I lab/qwen4.py model-check STATE $CQ/q4km/model-check-prose.bin            # and q5km, iq4xs
$E verify $MU4 $C4/warm-wiki-300.bin $CQ/q4km/model-check-prose.bin --vram-gb 9 --still [--batch N]
$PYCPU -I lab/qwen4.py expert-check $MU4 $CQ/q4km/expert-check-L.bin L 7           # L = 5, 20, 35
$E check $MU4 $CQ/q4km/expert-check-L.bin
```

| file in `$CQ` | bytes | SHA-256 |
|---|---|---|
| `q4km/model-check-prose.bin` | 75,867,088 | `f3dbf976cbc4179ed7672d02533e21ac84c2370d312cee0d5ebf888a2bbb348c` |
| `q5km/model-check-prose.bin` | 75,867,088 | `772ca04e81943215cb85f611659f783f499f6842d159191b67afbd060cc3996e` |
| `iq4xs/model-check-prose.bin` | 75,867,088 | `e37470bcb2ddeb3faef6cace10a9c1200b7fbf1a65667083ee27235fa936a0dd` |
| `q4km/expert-check-5.bin`, `-20`, `-35` | 16,392 each | `3c6627c7...`, `fe8425bf...`, `b3fe2e62...` |

On one build, with `main` at `1a36efd` (the runs with experts moving also after the change of "A
pass's moves" below, which nothing else here reaches):

| check | result | hash |
|---|---|---|
| UD-Q4_K_M, a step at a time and `--batch 46` (on an earlier build also 3 and 8) | all 1,840 picks of 8 the lab's; the same most likely token at 46 of 46; KL −6.7e-10; h′ within 1.2e-5 of its size; 3,909 experts in VRAM | `60a33d67c58763ac` |
| the same without `--still` (88 experts moved) | the same picks, tokens and KL; h′ within 3.1e-6 | `21dc5e3f7572de96`; since the moves arrive late (2026-12-06, `results/qwen4-35b.md`) 306 experts move and the hash is `1473da52e9df4fdb`, the same picks and KL; `KEYHOLE_LATE=0` gives the line as it was |
| `--batch 46 --long 1 --scratch-from 1` (every expert on the GPU by expert, RAM's through the scratch) | the same picks, tokens and KL; h′ within 5.1e-6 | `df8e07a8ebf5956c`; the same command on UD-Q4_K_XL `c09200d20c5c058d` and on UD-IQ4_XS `891f4e9347a00485` (2026-12-06, all picks the lab's) |
| UD-Q5_K_M, a step and `--batch 46` (on an earlier build also 4) | all 1,840 picks; 46 of 46; KL −2.2e-10; h′ within 3.0e-5 | `bca5f6ec7b18dfa3` |
| UD-IQ4_XS, a step and `--batch 46` (on an earlier build also 4) | all 1,840 picks; 46 of 46; KL −1.0e-9; h′ within 1.9e-6; 5,281 experts in VRAM | `ccedd55e2892fec9` |
| one expert of UD-Q4_K_M on the CPU: layers 5 (IQ4_XS, Q5_K), 20 (Q4_K, Q5_K), 35 (Q5_K, Q6_K) | 7.15e-7, 7.71e-7, 7.86e-7 of the largest output from the lab's | |

Exact with the drafting head (its 4-bit copy, the speed runs below) and never waiting
(`--no-wait 0`, with the head: 131.74 tok/s on the code prompt on an earlier build, nothing stood in
for, as VRAM and RAM hold every expert) load and write.

**h′ against the lab.** On UD-Q4_K_M and UD-Q5_K_M a step's h′ is up to 1.2e-5 and 3.0e-5 of its
size from the lab's, at token 41 and layer 30, where the 8-bit file's and the IQ4_NL-experts
file's are 1.6e-6 and 1.7e-6 and UD-IQ4_XS's 1.9e-6. It falls to 3.1e-6 with the experts moving
(more of them on the GPU) and is 5.1e-6 with all of them on the GPU. The CPU's products are no
further from the f64 product for Q5_K than for the other packings (above), so this was not
explained; the picks, the tokens and the KL are the lab's.

**The files the engine ran before**, the same build (with experts moving after that change too):
Flash-Next's `verify` `f6619eb5c28cdb77` a
step and as a batch of 46, `17824bbef4fa73ec` with experts moving, the budget of 8
`0887f49479e0968f`, `back` "the same bits at 9 of 9 rows" `2ccb92608d152a86`; Qwen4-35B-A3B's 8-bit
file `c01cb1a95f03ab1d` a step and as a batch, `29eeef05169b0f04` moving; its IQ4_NL-experts file
`7b1ae35bde8da98a`. The unit tests: 152 passed; with each fixture the 13 named `kquant`;
`kbench rewrites`: "the same bits"; `lab/qwen4.py selfcheck` passes.

## How far from the 8-bit file

As `results/qwen4-35b.md` measures the IQ4_NL-experts file: the 8-bit file's exact run kept, 250
tokens after the code prompt and after the prose prompt, the most likely token, no head, and each
file following it. The IQ4_NL-experts file again beside them, as the control of the same kept runs:

```
$E run $MQ4 engine/fixtures/qwen4-35b-warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --tokens 250 --ctx 32768 --ram-gb 24 --save KEPT.bin
$E run FILE engine/fixtures/qwen4-35b-warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --tokens 250 --ctx 32768 --ram-gb 24 --follow KEPT.bin
```

(and `engine/fixtures/qwen-ref-prose-tokens.bin` for prose)

| file | experts' bytes | code: the same most likely token, KL | prose |
|---|---|---|---|
| IQ4_NL experts (the control) | 18.1 GB | 240 of 249 (96.4%), 1.37e-2 | 243 (97.6%), 3.86e-2 |
| UD-IQ4_XS | 17.4 GB | 240 (96.4%), 1.77e-2 | 242 (97.2%), 3.64e-2 |
| UD-Q4_K_M | 20.2 GB | 239 (96.0%), 1.20e-2 | 241 (96.8%), 3.41e-2 |
| UD-Q5_K_M | 23.6 GB | 243 (97.6%), 5.90e-3 | 242 (97.2%), 2.01e-2 |

UD-Q4_K_M is a little closer to the 8-bit file than the IQ4_NL-experts file by the KL (12% on
both texts), UD-Q5_K_M half as far, and UD-IQ4_XS about as far (29% further on code, 6% nearer on
prose). The shares of the same token move by a token or two in 249
and tell them apart less. The control's own record (`results/qwen4-35b.md`) has 96.8% and 1.68e-2
on code: the 8-bit file's kept code run differs from that day's.

## Speeds

The 4-bit-experts word's settings (`results/qwen4-35b.md`; exact, the head's 4-bit copy, a
checking run in one piece, the head's list), 600 tokens, the most likely token, one run each:

```
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 \
  $E run FILE engine/fixtures/qwen4-35b-warm-wiki-1200.bin PROMPT --tokens 600 --ctx 32768 --ram-gb 16 --batch 1024 --head $HEAD4Q
```

After the code prompt (`$C/qwen-engine/code.bin`, 1,354 tokens):

| file | experts in VRAM | read, tok/s | written, tok/s | tokens a pass | VRAM's share of the written picks | ms a pass of 1, 2, 3, 4 positions |
|---|---|---|---|---|---|---|
| IQ4_NL experts | 5,688 | 532.40 | 138.02 | 2.11 | 88.9% | 12.2, 14.7, 17.1, 19.1 |
| UD-Q4_K_M | 4,372 | 484.55 | 138.18 | 2.47 | 84.0% | 13.5, 15.7, 19.1, 20.7 |
| UD-Q5_K_M | 4,452 | 485.71 | 134.88 | 2.12 | 91.8% | 12.5, 14.8, 17.7, 20.5 |
| UD-IQ4_XS | 6,159 | 519.19 | 140.18 | 2.11 | 92.6% | 11.7, 14.5, 17.4, 18.4 |

After the session-like prompt (`$C/qwen-keep/chat.bin`, 10,000 tokens):

| file | experts in VRAM | read, tok/s | written, tok/s | tokens a pass | VRAM's share | ms a pass of 1, 2, 3 positions |
|---|---|---|---|---|---|---|
| IQ4_NL experts | 5,688 | 671.66 | 120.91 | 1.68 | 91.3% | 11.5, 14.2, 17.2 |
| UD-Q4_K_M | 4,374 | 639.75 | 140.24 | 2.41 | 83.1% | 12.4, 16.0, 19.1 |

Each file writes its own text, and how often the head's drafts are kept follows the text: UD-Q4_K_M's
replies kept more (2.41 and 2.47 tokens a pass for 1.68 and 2.11), so its tok/s is the IQ4_NL file's
or more although its passes cost more. With the IQ4_NL file's passes (the same number of each
length) at each file's costs, the code reply would be written at 125.6 tok/s by UD-Q4_K_M, 133.6 by
UD-Q5_K_M and 137.9 by UD-IQ4_XS for 136.4 by the IQ4_NL file, and the session-like reply at about
109 by UD-Q4_K_M for 121: UD-Q4_K_M 8 to 10% slower for the same text, UD-Q5_K_M 2%, UD-IQ4_XS the
same.

**Where UD-Q4_K_M's time goes.** On the GPU its VRAM experts cost what IQ4_NL's do (2.7 and 2.9 us
a VRAM expert for 2.6 and 2.8, the experts 11% larger); its passes cost more because the CPU
computes more of the picks (16 to 17% for 9 to 11%) and each takes longer (32.9 and 33.4 us for
27.1 and 26.6: its experts are larger, and at RAM's rate, below). VRAM holds fewer of its experts
because they are larger on average (1.97 MB for 1.77) and because a slot of VRAM and of RAM holds
the largest expert of any layer (2.30 MB): 17 to 20% of the room in a slot of layers 0 to 31 is
unused. What slots of each layer's size would give, measured on the IQ4_NL file at the two numbers
(the code prompt, `--vram-gb 7.736` and `9.024`): 4,371 experts in VRAM wrote 132.15 tok/s and
5,099 wrote 135.14, both 2.05 tokens a pass, passes 0.2 to 0.6 ms cheaper: some 2%. Not built: VRAM's
slots are one size in every shared buffer, and the keys' room (`first`) is counted in that size.

**The CPU's experts at RAM's rate** (`kbench kq $MU4 2 250 1`, 1,045 to 1,082 experts of a kind in
2 GB of locked RAM, calls of 1 to 10 at random, a call's cost and an expert's fitted):

| gate and up, down | an expert's bytes | a plain read of them on 12 threads | us an expert, 3 fits |
|---|---|---|---|
| IQ4_XS, Q5_K | 1,835,008 | 66.7 GB/s: 27.5 us | 26.3, 26.4, 26.7 |
| Q4_K, Q5_K | 1,900,544 | 66.6 GB/s: 28.5 us | 28.3, 29.1, 28.5 |
| Q5_K, Q6_K | 2,301,952 | 66.6 GB/s: 34.6 us | 34.2, 34.4, 34.4 |

**A long piece's experts by expert** (`kbench kqmany $MU4 1024 5`, a layer's 256 experts in VRAM,
1,024 positions of 8 picks, 8,192 pairs; all the same bits): rows a half-workgroup by pairs a
column, 4x4 for the 4x8 the kernels had, ms a layer:

| gate and up, down | 4x8 | 4x4 | 8x4 | 2x8 | 2x4 | 1x8 |
|---|---|---|---|---|---|---|
| IQ4_XS, Q5_K | 11.63 | **9.79** | 9.97 | 18.19 | 19.27 | 36.72 |
| Q4_K, Q5_K | 9.19 | **7.78** | 10.70 | 11.20 | 12.59 | 20.70 |
| Q5_K, Q6_K | 9.41 | **8.58** | 10.14 | 11.22 | 13.34 | 21.77 |

In the engine, reading the session-like prompt: 6.7 to 6.8 ms a layer of a piece of 1,024, 0.98 us
a pair, for 7.6 to 8.0 and 1.11 with 4x8 (the IQ4_NL file's kernel: 5.3 to 5.5 and 0.71). The prompt
read at 639.75 tok/s for 631.92. The `--long 1` gate's hash is the same with either shape.

**A pass's moves.** A pass's experts that move into VRAM were packed while the moves were planned
when they are K-quants, on the way of the first draft step: on UD-Q4_K_M's code reply planning took
0.58 ms a pass and drafting 0.68, 1.21, 1.75 and 1.84 ms a pass of 1 to 4 positions (the IQ4_NL
file: 0.18; 0.55, 0.87, 1.24, 1.27). Packed on the packer's thread as IQ4_NL's are: 0.16 ms, and
0.68, 0.91, 1.28, 1.29; the same 600 tokens, at 138.18 tok/s for 136.92.

## The XL files, and every file like for like (2026-12-05, later)

Three more of the same repository's files, each second part a hard link to a file already there
with the same hub hash:

| file | bytes | SHA-256 | its second part |
|---|---|---|---|
| `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` | 24,719,106,144 | `c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8` | UD-Q4_K_M's (the n-gram table in IQ4_NL) |
| `Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf` | 27,838,636,640 | `763bd7a23d043d632ed6b98554fd29d9dfd9d2e89634c6bb805ddf1a3a4c954a` | UD-Q5_K_M's (Q5_1) |
| `Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf` | 30,450,999,392 | `078773c03d4bbedf5461189204de507bb064c3b6e4cfab6b5b3a24a6d53e7b8d` | the 8-bit file's (Q8_0) |

| | UD-Q4_K_XL | UD-Q5_K_XL | UD-Q6_K_XL |
|---|---|---|---|
| experts' gate and up | Q4_K in layers 0 to 23, Q5_K in 24 to 39 | Q5_K in 0 to 31, Q6_K in 32 to 39 | Q6_K |
| experts' down | Q5_K in 0 to 15, Q6_K in 16 to 39 | Q6_K | Q6_K |
| an expert | 1,900,544, 2,039,808 and 2,301,952 bytes by layer | 2,301,952 and 2,580,480 | 2,580,480 |
| output | Q6_K | Q8_0 | Q8_0 |
| token_embd | IQ4_NL | Q6_K | Q8_0 |
| every other matrix | Q8_0 but ple_key and ple_value (BF16), as UD-Q4_K_M | the same | the same |

What was new to the engine: the embedding's rows in IQ4_NL (the load keeps the embedding's ggml
type and decodes its rows by it), and experts with Q6_K gate and up, which the kernels computed
already (the CPU's and the GPU's experts tests now hold them too).

**Room.** A slot of RAM holds the largest expert of any layer: 2,314,240 bytes for UD-Q4_K_XL,
2,592,768 for the other two (whole pages a matrix). At the 4-bit word's settings (a context of
32,768, the head's 4-bit copy, 1.2 GB left to other programs) VRAM holds 4,411 of UD-Q4_K_XL's
experts and 3,885 of the others'; 16 GB of RAM holds 6,913 and 6,171 more, so UD-Q4_K_XL's 10,240
all fit and the other two's fit but some 180. 17 GB holds 6,556 of the 2.58 MB slots (10,441 with
VRAM's), which is every expert; the 10,240 experts of UD-Q6_K_XL alone take 26.4 GB, more than the
24 GB the 8-bit words lock of the PC's 32. Measured, the code reply below at 16 GB and at 17 GB:
UD-Q5_K_XL 101.25 and 101.57 tok/s, UD-Q6_K_XL 103.65 and 103.87, the drive 0.3 and 0.2% of the
written picks either way (experts the warm-up never used, read once).

**The gate**, as above (`lab/qwen4.py run`, 95, 100 and 96 s; `verify --vram-gb 9 --still`, a step
and `--batch 46`; one expert of the layer named):

| file | picks, top token, KL | h′ within | hash | one expert |
|---|---|---|---|---|
| UD-Q4_K_XL | 1,840 of 1,840, 46 of 46, 3.2e-11 | 1.8e-6 | `381635b3faf68f69` (3,909 experts in VRAM) | layer 20 (Q4_K, Q6_K): 8.12e-7 |
| UD-Q5_K_XL | the same, 1.9e-9 | 1.8e-6 | `5cf04e8ebdc5db2d` (3,487) | layer 35 (Q6_K, Q6_K): 8.79e-7 |
| UD-Q6_K_XL | the same, 6.9e-10 | 1.8e-6 | `0327825f23a1ce3d` (3,487) | layer 5 (Q6_K, Q6_K): 4.91e-7 |

`$CQ/q4kxl`, `q5kxl`, `q6kxl` hold the check files (75,867,088 bytes each) and the experts'.
`lab/qquants.py` against the 8-bit file: each packing within its rounding as before (Q6_K 0.019 to
0.021, Q5_K 0.038 to 0.041, Q4_K 0.080 to 0.082, Q5_1 0.038, IQ4_NL 0.076 and the embedding's
0.078, BF16 0.005; the largest block 0.57 of its row's size off in the IQ4_NL embedding, 0.15 of
its own). On the same build the files the engine ran before keep their hashes: Flash-Next's
`f6619eb5c28cdb77` a step and as a batch, the 8-bit 35B's `c01cb1a95f03ab1d`, the IQ4_NL-experts
35B's `7b1ae35bde8da98a`, and the three files above `60a33d67c58763ac`, `bca5f6ec7b18dfa3`,
`ccedd55e2892fec9`; the unit tests 152 passed. With `main` at `64223f8` (the router's picks of the
fifteenth kernel pass) merged too: Flash-Next's `f6619eb5c28cdb77` as a batch, the IQ4_NL-experts
file's `7b1ae35bde8da98a`, the XL files' three hashes, and the unit tests again; the speeds below
were not measured again there.

**How far from the 8-bit file**, the same kept runs as above:

| file | code: the same most likely token, KL | prose |
|---|---|---|
| UD-Q4_K_XL | 241 of 249 (96.8%), 9.44e-3 | 244 (98.0%), 2.73e-2 |
| UD-Q5_K_XL | 243 (97.6%), 4.70e-3 | 245 (98.4%), 1.16e-2 |
| UD-Q6_K_XL | 242 (97.2%), 5.38e-3 | 247 (99.2%), 6.23e-3 |

Each XL file is nearer than the file of its name without XL (UD-Q4_K_M 1.20e-2 and 3.41e-2, UD-Q5_K_M
5.90e-3 and 2.01e-2), and UD-Q6_K_XL, whose fixed weights are the 8-bit file's, the nearest on prose.

**Like for like.** The speeds above are each file's own reply. Here every file writes the same 600
tokens: the IQ4_NL-experts file's reply after the code prompt and after the session-like prompt,
kept (`--save`), and each file following it (`--follow`) with the head and the 4-bit word's
settings, its drafts kept while they are the kept tokens. Every run keeps every token's logits for
the comparison, which costs some 10% of the speed of a run that does not, the same for every file.
After `main` at `02337af` (the write-backs and the delta rule of that day's kernels):

```
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 \
  $E run FILE engine/fixtures/qwen4-35b-warm-wiki-1200.bin PROMPT --tokens 600 --ctx 32768 --ram-gb 16 --batch 1024 --head $HEAD4Q --follow KEPT.bin
```

The code reply (2.11 to 2.16 tokens a pass for every file):

| file | experts in VRAM | written, tok/s | against the IQ4_NL file | VRAM's share of the written picks | ms a pass of 1, 2, 3, 4 positions | the CPU's experts, us each |
|---|---|---|---|---|---|---|
| IQ4_NL experts | 5,666 | 128.34 | | 88.8% | 12.9, 15.6, 19.3, 20.1 | 28.8 |
| UD-IQ4_XS | 6,138 | 127.03 | −1% | 90.8% | 12.5, 15.4, 20.4, 20.4 | 30.8 |
| UD-Q4_K_M | 4,358 | 111.85 | −13% | 81.5% | 14.6, 17.8, 22.4, 23.4 | 35.8 |
| UD-Q5_K_M | 4,436 | 107.19 | −16% | 82.6% | 15.1, 18.4, 23.5, 26.0 | 40.8 |
| UD-Q4_K_XL | 4,411 | 102.63 | −20% | 82.2% | 14.6, 19.0, 25.4, 29.3 | 31.4 |
| UD-Q5_K_XL | 3,885 | 101.25 | −21% | 79.1% | 15.9, 19.3, 25.6, 26.2 | 40.9 |
| UD-Q6_K_XL | 3,885 | 103.65 | −19% | 79.0% | 15.7, 19.3, 24.1, 27.2 | 43.0 |

The session-like reply (1.74 to 1.76 tokens a pass): the IQ4_NL file 114.28 tok/s (passes 12.4,
16.1, 17.9 ms), UD-Q4_K_M 103.04 (−10%; 13.7, 17.7, 21.0), UD-Q4_K_XL 103.56 (−9%; 13.6, 17.7,
20.2). It read the 10,000-token prompt at 802.80, 755.73 and 763.09 tok/s.

**Where the K-quant files lose.** On the GPU's clock their passes cost what the IQ4_NL file's do;
the difference is the CPU's experts, which the GPU waits for: more picks fall to the CPU (VRAM holds
fewer and larger experts, in slots of the largest), and each costs more in a pass of several
positions, where an expert is computed for two to four inputs at once. Calls of 1 to 10 experts of
each kind at random in 1.5 to 2 GB of locked RAM, an expert's cost fitted three times: one input on
UD-Q4_K_M's file (`kbench kq $MU4 2 250 1`, above), three on UD-Q4_K_XL's (`kbench kq FILE 1.5 250
3`); the IQ4_NL file through the engine's own call (`kbench experts $MQ4E 2 250 1`, and `3`):

| gate and up, down | bytes | one input, us | three inputs, us | a plain read of the bytes, us |
|---|---|---|---|---|
| IQ4_NL | 1,769,472 | 25.4 to 27.5 | 30.1 to 32.1 | |
| Q4_K, Q5_K | 1,900,544 | 28.3 to 29.1 | 33.9 to 41.8 | 29.4 |
| Q4_K, Q6_K | 2,039,808 | | 44.6 to 46.3 | 31.4 |
| Q5_K, Q6_K | 2,301,952 | 34.2 to 34.4 | 46.3 to 47.3 | 35.5 |

So with three inputs the K-quants' CPU kernel is 11 to 27% slower per byte than IQ4_NL's (Q6_K's
down the most), where with one it reads at RAM's rate. The cause given here then, that decoding a
Q6_K block takes more instructions, was a guess; the next section measures the kernel itself, and
finds that most of what the K-quant files lose is elsewhere.

## The CPU's experts of several inputs, and an AVX2 path (2026-12-05, evening)

With `main` at `076baf4` merged. Two changes to the K-quants' CPU kernel (`kquants.rs`), each
keeping every product's bits (the unit tests against the scalar reference; the six files' gates
keep their hashes, a step and as a batch, and one expert of each kind its difference from the
lab's):

- **Rows side by side**: 4 rows at once for one input and 2 for two to four, each block of a row
  decoded once and each piece of an input loaded once for those rows; each of a row's 16 partial
  sums is still its own chain of fused multiply-adds in the same order. R rows read side by side are
  R streams, which the CPU's own prefetching did not follow: without asking for the next R rows'
  bytes ahead (a block of each a step) the experts from RAM were up to a third slower than one row
  at a time. Down's tasks take rows in fours. `KEYHOLE_KQ_ROWS=1` takes one row at a time.
- **Lookups**: Q4_K's and IQ4_XS's weights come out of a lookup in each sub-block's 16 values,
  made once by the fused multiply-subtract (Q4_K) or the product (IQ4_XS) that made each weight
  before, so the same values.

**The kernel in the core's cache** (`kbench kqcore FILE`: the first 64 rows of a layer's gate and
256 of its down, of each packing the file's experts have, through `gemv_many` for 1, 2, 3, 4 and 8
inputs; the best of 5 runs of 2,000 products, on one core's first thread and then on both of its
threads; GB/s of weights). The kernel as merged (`09d4719`) and now, back to back, on UD-Q4_K_XL's,
UD-Q6_K_XL's and UD-IQ4_XS's matrices:

| matrix | | 1 input | 2 | 3 | 4 | 8 |
|---|---|---|---|---|---|---|
| Q4_K gate | as merged | 7.9, 9.1 | 7.2, 8.9 | 7.0, 6.2 | 4.6, 4.8 | 2.1, 2.1 |
| | now | 11.7, 12.3 | 9.6, 9.9 | 8.1, 8.5 | 6.6, 7.0 | 2.4, 2.2 |
| Q5_K gate | as merged | 10.0, 9.5 | 8.8, 9.2 | 7.6, 7.5 | 6.7, 5.9 | 2.5, 2.3 |
| | now | 9.9, 10.7 | 9.3, 9.5 | 8.0, 8.5 | 6.8, 7.2 | 2.5, 2.3 |
| Q6_K gate | as merged | 10.2, 13.1 | 10.2, 11.4 | 9.1, 8.9 | 8.4, 7.1 | 3.5, 3.2 |
| | now | 11.0, 13.4 | 10.7, 10.3 | 9.9, 9.6 | 8.5, 9.1 | 3.4, 3.1 |
| IQ4_XS gate | as merged | 9.9, 11.7 | 8.8, 9.5 | 6.9, 5.8 | 4.6, 4.3 | 2.0, 2.0 |
| | now | 10.8, 11.2 | 9.2, 9.2 | 7.5, 7.8 | 5.8, 6.5 | 2.3, 2.1 |
| Q4_K down | as merged | 9.6, 8.9 | 6.8, 8.9 | 7.0, 7.4 | 5.6, 6.4 | 3.6, 3.0 |
| | now | 11.1, 11.9 | 9.0, 9.7 | 6.6, 8.2 | 6.4, 7.0 | 3.2, 3.4 |
| Q5_K down | as merged | 9.9, 9.3 | 8.5, 9.3 | 7.0, 8.1 | 6.6, 7.2 | 4.3, 3.6 |
| | now | 10.0, 10.6 | 9.0, 9.0 | 7.8, 8.1 | 6.8, 7.1 | 4.3, 4.5 |
| Q6_K down (UD-Q4_K_XL's layer 16) | as merged | 11.3, 12.7 | 9.6, 10.5 | 8.1, 9.4 | 7.5, 8.7 | 5.1, 5.1 |
| | now | 11.5, 13.1 | 10.5, 10.0 | 9.3, 10.1 | 8.0, 8.5 | 5.2, 4.4 |
| IQ4_NL gate (the 4-bit-experts file's kernel, not changed; an earlier run that day) | | 12.8, 15.0 | 10.8, 10.5 | 8.4, 6.7 | 6.4, 4.8 | 2.4, 2.2 |

Runs of one build differ by up to some 15%. To read RAM at its rate (66 GB/s on 12 threads) each of
the 8 cores must take some 8.3 GB/s: every kernel now has room for that in the cache with one and
two inputs, about that with three, and only Q6_K's (the fewest weights a byte) with four; IQ4_NL's
falls short from three inputs. The change raised Q4_K's one-input rate the most (the lookups, 35 to
48%) and the rates of two to four inputs by 0 to 40%.

**From RAM** (`kbench kq FILE 3 250 N`: 3 GB of a kind's experts in locked RAM, calls of 1 to 10 at
random, an expert's cost fitted three times; the median of the three, us an expert; the two builds
back to back):

| file, gate and up and down | a plain read | 1 input: as merged, now | 2 | 3 | 4 |
|---|---|---|---|---|---|
| UD-Q4_K_XL, Q4_K and Q5_K | 28.8 to 29.5 | 31.8, 29.8 | 30.8, 28.4 | 40.1, 37.0 | 40.1, 36.5 |
| UD-Q4_K_XL, Q4_K and Q6_K | 30.7 to 31.9 | 36.7, 34.1 | 37.3, 33.8 | 41.5, 38.1 | 52.3, 47.4 |
| UD-Q4_K_XL, Q5_K and Q6_K | 34.6 to 35.6 | 36.2, 36.8 | 40.4, 38.7 | 47.2, 43.9 | 57.0, 52.1 |
| UD-Q6_K_XL, Q6_K and Q6_K | 38.9 to 40.4 | 43.4, 42.2 | 44.3, 40.2 | 47.6, 42.9 | 52.6, 47.6 |
| UD-IQ4_XS, IQ4_XS and Q4_K | 25.8 to 26.4 | 26.7, 28.0 | 29.4, 28.6 | 33.8, 33.9 | 48.1, 39.4 |
| the IQ4_NL file (`kbench experts`, an earlier run that day) | | 24 to 26 | 23 to 25 | 27 to 31 | 35 to 39 |

So with one and two inputs the K-quants' experts now come from RAM within 0 to 10% of a plain read
of their bytes (as merged, up to 20%; UD-IQ4_XS's one-input 28.0 for 26.7 is within what repeats of
one build differ by, 24.8 to 25.4 in another run that day), with three 9 to 29% above it (IQ4_NL's
2 to 17%), and with four 20 to 53% (IQ4_NL's 32 to 47%): with three and four 0 to 18% sooner than
as merged.

**In the engine** the change is worth little. Like for like as in the section before (each file
writing the IQ4_NL file's kept code reply, with the head and the 4-bit word's settings), in one
sitting:

| file | experts in VRAM | written, tok/s | against the IQ4_NL file | VRAM's share of the written picks | ms a pass of 1, 2, 3, 4 positions | the CPU's experts, ms a written token |
|---|---|---|---|---|---|---|
| IQ4_NL experts | 5,558 | 133.87 | | 88.3% | 12.5, 14.8, 18.5, 19.4 | 1.4 |
| UD-IQ4_XS | 6,024 | 134.91 | +1% | 90.2% | 11.8, 14.6, 19.0, 19.4 | 1.2 |
| UD-Q4_K_M | 4,276 | 118.21 | −12% | 81.0% | 13.8, 16.7, 21.0, 24.4 | 2.4 |
| UD-Q5_K_M | 4,355 | 114.99 | −14% | 82.1% | 14.1, 17.2, 21.8, 24.5 | 2.7 |
| UD-Q4_K_XL | 4,328 | 119.24 | −11% | 81.7% | 13.8, 16.5, 21.4, 22.2 | 2.4 |
| UD-Q5_K_XL | 3,811 | 106.47 | −20% | 78.6% | 15.5, 18.4, 24.0, 25.2 | 3.1 |
| UD-Q6_K_XL | 3,810 | 103.76 | −22% | 78.6% | 15.6, 19.2, 24.1, 27.3 | 3.2 |

In the same sitting, the engine with the kernel as merged: UD-Q4_K_XL 116.78 tok/s (the CPU's
experts 2.6 ms a written token), UD-Q4_K_M 119.01 (2.4); with `KEYHOLE_KQ_ROWS=1` (the lookups, one
row at a time): UD-Q4_K_M 119.43, UD-Q4_K_XL 119.76, UD-Q6_K_XL 105.22, the CPU's experts' times
the same as with rows side by side. So 2% on UD-Q4_K_XL, from the lookups (its layers with Q4_K
gate and up and a Q6_K down were the one group that did not read at RAM's rate with one input), and
nothing measurable on the others. A written token's CPU experts are mostly computed for one input:
an expert VRAM does not hold is seldom picked by two positions of one pass. The other differences
from the section before (UD-Q4_K_XL −20% there, −11% here) come from what else changed in between;
the IQ4_NL file itself wrote 128.34 tok/s there.

What still sets the K-quant files apart is how many picks fall to the CPU and the bytes of each:
VRAM holds fewer and larger experts (78.6 to 82.1% of the written picks in VRAM for 88.3%), and the
CPU's experts take 2.4 to 3.2 ms a written token for the IQ4_NL file's 1.4, at RAM's rate.

**Slots of each layer's size: not built.** VRAM holds each layer's experts in slots of its own, but
every slot, and the stride the kernels and the moves step by, is the largest expert's size
(`Store::expert_bytes`, in `room.rs`, `moves.rs`, `layout.rs` and `open.rs`), and the keys' room is
counted in slots of that size. Slots of each layer's size would hold 17% more of UD-Q4_K_M's
experts in the same bytes (1.97 MB on average for slots of 2.30), 10% more of UD-Q4_K_XL's (2.09
for 2.30) and 9% more of UD-Q5_K_XL's (2.36 for 2.58); the other three files' experts are of one
size. By the IQ4_NL file's measurement under "Speeds" (17% more experts in VRAM, 2.3% faster), that
is some 2% on UD-Q4_K_M and about 1.3% on the two XL files. It changes how VRAM's room is laid out
and lent to the keys, which other work on the keys' room changes at the same time.

### The AVX2 path

A CPU without AVX-512 computed the K-quant experts with the scalar reference. `kquants.rs` now has
a path on AVX2 with FMA and F16C: each of a row's 16 partial sums is the same lane's chain of fused
multiply-adds, in two vectors of 8, folded the same way, and every weight the same value (Q4_K's and
Q5_K's by the fused multiply-subtract, Q6_K's codes and IQ4_XS's levels as signed bytes, the levels
by a lookup of bytes), so its bits are the AVX-512 path's and the reference's. It takes two rows at
once for one input. `engine/src/simd.rs` picks the path, the best this CPU has, which
`KEYHOLE_SIMD=avx2` or `KEYHOLE_SIMD=scalar` lowers (the same switch picks `mxfp4.rs`'s and
`sampling.rs`'s paths).

- The unit tests take each path whatever the switch says (`the_fast_kernel_gives_the_reference_to_the_bit`;
  `a_batch_gives_each_vector_its_own_bits`, 1 to 8 vectors and 11, on 7 rows), and pass with
  `KEYHOLE_SIMD=avx2` and with `scalar` set; both fixtures' real blocks give the same bits on each
  (`real_blocks_of_the_file: 10 matrices, 384 rows` and `336 rows, the same bits as the reference
  and the lab's weights`).
- With `KEYHOLE_SIMD=avx2` the gates give the hashes they give on AVX-512: UD-Q4_K_M
  `60a33d67c58763ac` a step and as a batch, UD-Q5_K_M `bca5f6ec7b18dfa3` both, UD-IQ4_XS
  `ccedd55e2892fec9` both, UD-Q5_K_XL `5cf04e8ebdc5db2d` as a batch, UD-Q6_K_XL `0327825f23a1ce3d`
  both; `check` on UD-Q4_K_M's layers 5, 20 and 35, UD-Q5_K_XL's 35 and UD-Q6_K_XL's 5: 7.15e-7,
  7.71e-7, 7.86e-7, 8.79e-7 and 4.91e-7 of the largest output from the lab's, as on AVX-512.
- Its speed here, the path forced on this PC's Zen 4: in the core's cache (as above) Q4_K's gate 8.7
  and 9.3 GB/s with one input, 6.4 with two, 4.9 and 5.1 with three, 4.5 and 4.1 with four; Q6_K's
  gate 11.5 and 11.9, 10.7 and 10.3, 9.2 and 9.0, 6.1 and 6.9; IQ4_XS's 8.7 and 9.1, 7.9, 6.5 and 6.0,
  4.8 and 4.6. From RAM, UD-Q4_K_XL's three groups with one input 32.3, 32.8 and 35.6 us an expert
  for plain reads of 29.9, 31.5 and 34.7 (one row at a time: 36.1, 37.9 and 38.2); with two, 41.4,
  44.9 and 42.2.

On the same build the files the engine ran before keep their hashes (the IQ4_NL-experts 35B's
`7b1ae35bde8da98a`, Flash-Next's `f6619eb5c28cdb77`), and the unit tests: 152 passed.

## Slots of each layer's size: 5 to 9% on the files whose experts differ by layer (2026-12-06)

Every slot of VRAM was as large as the largest expert of any layer. UD-Q4_K_M's experts are 1.84,
1.90 and 2.30 MB by layer, so 17% of a slot of its layers 0 to 31 held nothing; UD-Q4_K_XL and
UD-Q5_K_XL are alike. Each shared buffer of VRAM now holds layers of one expert size, in slots of
that size (`engine/src/qwen4/layout.rs`: `slot_sizes`, `deal_by_size`), so the same bytes hold
more experts. The keys' room is still counted in slots of the largest expert, and a buffer's
first expert lies past it (`below`); the kernels step from an expert to the next by its layer's
slot (`quants.rs`, `EXPERT`; a batch's `units`), and the moves, the keys' room and the checkpoints
copy a slot of the layer's size. It applies where each size fills whole buffers and the batch's
rows are not lent (`KEYHOLE_LEND` keeps slots of the largest). A file with one expert size
(UD-Q5_K_M, UD-Q6_K_XL, UD-IQ4_XS, the IQ4_NL-experts file, Flash-Next) is laid out as before.
`KEYHOLE_SLOTS=0`: every slot the largest, as before.

`--vram-gb G` still counts experts of the largest size, so the gates pin the same experts and
print the same hashes (below). Without it, as the launch words and the app load, VRAM holds more.

**Like for like.** Each file follows the 600 tokens the IQ4_NL-experts file wrote after the
session-like prompt (`--save`, then `--follow`: every file writes that text and keeps every
token's logits, which costs each run alike some 10% of its speed). The 4-bit word's settings, a
context of 65,536, the build before and this one back to back in one rig job:

```
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 \
  $E run FILE engine/fixtures/qwen4-35b-warm-wiki-1200.bin $C/qwen-keep/chat.bin --tokens 600 --ctx 65536 --ram-gb 16 --batch 1024 \
  --head $HEAD4Q --follow KEPT.bin          # KEPT.bin: the same command on $MQ4E with --save KEPT.bin
```

| file, pair | experts in VRAM, before and now | VRAM's share of the written picks | the GPU's wait for the CPU's sums, ms a token | written, tok/s |
|---|---|---|---|---|
| UD-Q4_K_M, the old build first | 4,143 and 4,838 | 79.6% and 84.7% | 2.48 and 1.86 | 89.70 and **95.18** (+6.1%) |
| UD-Q4_K_M, the new build first | 4,143 and 4,838 | 79.6% and 84.7% | 2.20 and 1.69 | 92.14 and **97.07** (+5.4%) |
| UD-Q4_K_XL, one pair | 4,197 and 4,635 | 80.3% and 83.3% | 2.42 and 1.65 | 91.66 and **99.94** (+9.0%) |

- A pass of UD-Q4_K_M that checked one position took 13.4 and 13.2 ms for 14.1 and 13.9; of two,
  17.4 and 17.5 for 19.0 and 18.6; of three, 21.1 and 19.9 for 22.2 and 20.9.
- The distance from the kept text did not move: the same most likely token at 551 of 599
  positions either way, a mean KL of 5.97e-2 for 5.98e-2.
- The prompt was read 1% slower on UD-Q4_K_M (744.2 and 741.1 tok/s for 751.1 and 751.3): VRAM's
  experts take more of a piece's (expert, position) pairs (7,027 a layer for 6,716, at 0.98 us
  each), and the GPU is what limits the read. On UD-Q4_K_XL it went the other way in its one pair
  (757.6 for 730.6).
- The IQ4_NL-experts file loads and writes as before (5,388 experts both builds, the same text,
  106.03 and 107.79 tok/s in one pair).
- What the profile said before the change, on the old build: on each file's own text the files
  cannot be compared (UD-Q5_K_M 62.9 us an expert of the CPU's and UD-Q4_K_M 34.0: the passes of
  2 to 8 positions differ with the text); following one text UD-Q4_K_M takes 37 to 40 us. From
  RAM the CPU's kernel reads at the rate of a plain read of the same bytes with one input and with
  two (`kbench kq FILE 3 250 N`: UD-Q4_K_M's three groups 27.3 to 28.1, 28.3 to 30.1 and 33.7 to
  39.6 us an expert for reads of 28.3, 29.7 and 34.6; UD-Q5_K_M 32.8 to 37.4 with one input and
  35.6 to 36.8 with two, for 35.1 and 34.6). So the kernel was not what held these files back:
  it was how many of a token's picks fall to the CPU, which the experts VRAM holds decide.

**The gates on this build** (`results/README.md`, "The gates"): the unit tests 168 passed; the
`kquant` tests with the two fixtures as before (13 passed each, "the same bits", the GPU "within
1e-5"); the 8-bit file `c01cb1a95f03ab1d` a token at a time, `--batch 4` and `--batch 46`, and
its head's cache `eed15236e4922751`; the IQ4_NL-experts file `7b1ae35bde8da98a` (also `--batch
46`); UD-IQ4_XS `ccedd55e2892fec9`; UD-Q5_K_M `bca5f6ec7b18dfa3`; UD-Q4_K_M `60a33d67c58763ac`
(also `--batch 46`), with experts moving `21dc5e3f7572de96`, and `--batch 46 --long 1
--scratch-from 1` `df8e07a8ebf5956c`; UD-Q4_K_XL `381635b3faf68f69`, UD-Q5_K_XL
`5cf04e8ebdc5db2d` (both also `--batch 46`), UD-Q6_K_XL `0327825f23a1ce3d`; Flash-Next
`f6619eb5c28cdb77` (also `--batch 46`) and its `back` `2ccb92608d152a86`. Every load pinned its
hot set.

**The keys' room with slots of two sizes**, on UD-Q4_K_M (`KEYHOLE_ROOM_X=X` counts a position X
times for the room, so that the gate's few tokens reach the experts' slots; `--vram-gb 9 --still`
in each):

| check | what happened | result |
|---|---|---|
| `verify ... --ctx 32768`, X = 100, and with `--batch 46` | the keys reach slots 2 to 6; 20 experts move to other slots at each, none leaves | `60a33d67c58763ac`, the gate's hash |
| the same, X = 1,000 | the context fills; every expert in its way moves | `60a33d67c58763ac` |
| `verify ... --ctx 131072`, X = 1,000 | 40 steps of the keys to slot 41, experts move, none has left yet | `60a33d67c58763ac` |
| the same, X = 3,000 | the context fills and experts leave VRAM | all 1,840 picks, KL -6.7e-10, `13ffb46ad665b686` |
| `back $MU4 $C4/warm-wiki-300.bin $C/qwen-ref/code-tokens.bin --batch 4 --tokens 8 --at 40 --ctx 32768`, X = 100 | 5 steps of the keys, a checkpoint taken up again, the context started again | "the same bits at 9 of 9 rows", `a72705f942b1802a` |
| `back ... --ctx 131072`, X = 1,000 | 21 steps of the keys | "the same bits at 9 of 9 rows", `a72705f942b1802a` |
| `back ... --ctx 131072`, X = 2,500 | experts leave and come back when the context starts again | all 600 and all 1,600 picks, "the same bits at 9 of 9 rows", `d0b2c97494f4e6ce` |

Not measured: UD-Q5_K_XL's speed; a context past 65,536 in a run; a reply drawn as the server
draws; the batch's rows lent with these files; `back` on these files without the room's switch.

## The files after the round on reading and writing, and at a full context (2026-12-06, night)

The build before (1563cf3, with slots of each layer's size) and 97ceee3 (moves that arrive late and up
to 8 a step, the read's waits gone, a checking run's commands made ahead), both run from one folder,
one after the other in one job, each file following one kept text: the IQ4_NL-experts file's reply to
the session-like prompt with the most likely token (`--follow`, `GREEDY=1`), and its drawn reply
(`--follow`, temperature 1, top-p 0.95, top-k 20, seed 1). A context of 65,536, the 4-bit head, 16 GB
of RAM, `KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1`, every token's logits kept (which
costs every run alike). One run of each:

| file, text | experts in VRAM | written, tok/s | read, tok/s | RAM's share of the written picks | a pass of 1, 2, 3 positions, ms |
|---|---|---|---|---|---|
| UD-Q4_K_M, most likely | 4,859 | 99.13 → 105.50 (+6.4%) | 765.6 → 792.4 | 15.2% → 9.9% | 13.0, 17.3, 19.2 → 12.3, 15.6, 18.5 |
| UD-Q4_K_M, drawn | 4,859 | 93.28 → 98.86 (+6.0%) | 761.2 → 789.9 | 12.5% → 9.2% | 12.7, 17.2, 19.9 → 12.1, 16.0, 18.3 |
| UD-Q4_K_XL, most likely | 4,654 | 98.17 → 105.72 (+7.7%) | 763.9 → 792.1 | 16.2% → 10.6% | 13.2, 17.5, 19.6 → 12.2, 16.1, 18.2 |
| UD-Q4_K_XL, drawn | 4,654 | 93.07 → 97.65 (+4.9%) | 749.6 → 759.5 | 13.5% → 10.0% | 12.6, 17.5, 19.9 → 12.2, 16.6, 18.6 |
| UD-IQ4_XS, most likely | 5,871 | 106.08 → 107.23 (+1.1%) | 700.9 → 726.0 | 9.6% → 6.7% | 12.0, 15.9, 18.4 → 12.0, 15.3, 18.2 |
| UD-IQ4_XS, drawn | 5,871 | 96.07 → 102.73 (+6.9%) | 700.3 → 726.4 | 7.7% → 5.9% | 12.2, 16.8, 19.9 → 11.5, 15.5, 18.4 |
| UD-Q5_K_M, most likely | 4,239 | 88.71 → 90.59 (+2.1%) | 739.4 → 770.2 | 19.6% → 12.2% | 14.2, 19.1, 23.4 → 14.5, 18.9, 19.9 |
| UD-Q5_K_M, drawn | 4,239 | 86.65 → 86.28 (−0.4%) | 733.4 → 768.3 | 16.3% → 12.0% | 13.3, 18.9, 22.4 → 13.7, 18.3, 23.1 |

The moves that arrive late are made on every one of these files at these settings: 16 GB of RAM holds
every expert VRAM lacks and twice the moves' room (370 to 414 jobs in 600 tokens), and RAM's share of
the written picks falls by a quarter to a third. The read is 3 to 5% faster on every file but one
drawn run of UD-Q4_K_XL (+1.3%).

**UD-Q5_K_M's runs repeat less.** Two runs of 97ceee3 on one text wrote 90.59 and 95.74 tok/s (most
likely) and 86.28 and 87.73 (drawn), where two runs of one build on the IQ4_NL-experts file differ by
0.3%. With `KEYHOLE_LATE=0` the same job gave 87.40 and 74.57. The CPU's experts are what varies:
a layer whose one expert the CPU computes took it 89 to 135 us with late moves and 94 to 190 without
(UD-Q4_K_M's: 67 us; the same expert's bytes read from RAM, 36 us; `kbench kq` on this file's
experts, a call of one: 52 to 58 us). Not explained here.

**The read's experts by expert** (the GPU's clock, 97ceee3, a piece of 1,024 positions, the drawn
text): the IQ4_NL-experts file 5.2 ms a layer, 0.71 us an (expert, position) pair; UD-Q4_K_M 7.0 ms,
0.98 us; UD-Q4_K_XL 6.8 ms, 0.95 us; UD-IQ4_XS 9.0 ms, 1.20 us, for experts smaller than the
IQ4_NL file's (1.70 MB for 1.77). A pair of pieces takes 58 to 64 ms a layer on the IQ4_NL-experts
file, 63 to 67 on UD-Q4_K_M and 69 to 71 on UD-IQ4_XS.

### A context of 262,144 with 16-bit keys

Each file's load at `--ctx 262144` with `KEYHOLE_KV16=1` and the word's settings (16 GB of RAM), on
97ceee3, and what the load says of a full context's keys:

| file | experts in VRAM at the load | at a full context | RAM's slots | experts VRAM then lacks | left to the drive at 16 GB | RAM that holds them all |
|---|---|---|---|---|---|---|
| IQ4_NL experts | 4,919 | 1,899 | 8,979 | 8,341 | none | 16 GB |
| UD-Q4_K_M | 4,390 | 1,666 | 6,913 | 8,574 | 1,661 | 20 GB (19.84) |
| UD-Q4_K_XL | 4,214 | 1,642 | 6,913 | 8,598 | 1,685 | 20 GB (19.90; 8,642 slots) |

A RAM slot of either K-quant file is 2,314,240 bytes, the largest expert's; the moves that arrive late
also want twice the moves' room beside every expert VRAM lacks, so 21 GB keeps them on through a full
context. RAM's slots are still of the largest expert's size: slots of each layer's size would hold
some 7,650 of UD-Q4_K_XL's experts in 16 GB, still some 950 short. Not built.

Its speed there (4d0280d, one job, each run following the kept drawn reply of the session-like
prompt with the drawn flags, `--ctx 262144`, `KEYHOLE_KV16=1`, the word's settings; VRAM held what a
full context leaves each file, by `--vram-gb 3.78`, 1,642 of UD-Q4_K_XL's experts, and `--vram-gb
3.361`, 1,899 of the IQ4_NL-experts file's; `--vram-gb` counts experts of a file's largest size):

| file, RAM | written, tok/s | read, tok/s | the written picks: VRAM, RAM, the drive | moves that arrive late | a pass of 1, 2, 3 positions, ms | the GPU idle for the CPU's sums, ms a token | the CPU's experts, ms a token |
|---|---|---|---|---|---|---|---|
| UD-Q4_K_XL, 16 GB | 70.55 | 599.3 | 57.6%, 41.8%, 0.6% (2.1 picks a token) | off: RAM holds 6,913 of the 8,598 VRAM lacks | 16.1, 22.4, 28.9 | 5.04 | 4.88 |
| UD-Q4_K_XL, 21 GB | 74.13 | 587.9 | 66.5%, 33.5%, 0 | on (624 jobs) | 15.1, 22.5, 27.1 | 3.80 | 4.34 |
| IQ4_NL experts, 16 GB | 88.41 | 694.5 | 70.2%, 29.8%, 0 | on (627 jobs) | 13.2, 18.3, 21.4 | 2.42 | 2.89 |

At 21 GB UD-Q4_K_XL wrote 5% faster than at 16, most of it the moves that arrive late, which 16 GB
leaves off (VRAM's share 57.6% to 66.5%); the drive's reads at 16 GB were few (none waited for). At a
full context it stays 16% slower to write and 14 to 15% slower to read than the IQ4_NL-experts file:
the CPU's experts, 4.3 to 4.9 ms a written token for 2.9. Single runs.

### IQ4_XS's levels from workgroup memory

The GPU's kernels that decode IQ4_XS (UD-IQ4_XS's experts, UD-Q4_K_M's in layers 0 to 7) took a
code's level from a constant array, which this card's driver reads from memory with the weights'
loads; they now take it from a table in workgroup memory that each workgroup's first thread fills
(`kquant_kernels.rs` `shared`, as `qwen4_kernels/products.rs` `levels_shared` does for IQ4_NL). The
same levels, so the same bits: UD-IQ4_XS's gate `ccedd55e2892fec9` a step and as a batch of 46, its
experts by expert (`--batch 46 --long 1 --scratch-from 1`) `891f4e9347a00485` on both builds,
UD-Q4_K_M's `df8e07a8ebf5956c`; the `kquant` tests with UD-IQ4_XS's rows. `KEYHOLE_XS_LEVELS=0` takes
them from the constant array as before.

UD-IQ4_XS, 97ceee3 and the change in turn in one job, following the drawn and the most likely kept
texts: the GPU's shared and VRAM experts 1.74 and 1.69 ms a written token for 1.60 and 1.56 (8%
shorter, 3.0 us a VRAM expert for 2.9 and 2.8); written 104.38 → 105.01 and 110.41 → 111.94 tok/s
(+0.6%, +1.4%), passes of one position 11.5 and 11.6 ms for 11.4. A pass waits for the CPU's experts
after its picks, so only its layers whose experts are all in VRAM gain. The read is as fast as before
(728.4 and 728.0 tok/s): the experts by expert of a piece take 1.20 us a pair with either table.

### What the read's experts by expert are made of on K-quants

`kbench isa` (the machine code the driver makes, as the engine's kernels are built) of the experts by
expert at the 35B's shapes: IQ4_NL's gate (`many`, ROWS=512 BLOCKS=64 PERIOD=9) and Q4_K's
(`many_q4k`, ROWS=512 BLOCKS=8), Q5_K's and Q6_K's down (ROWS=2048 BLOCKS=2):

| kernel | registers | workgroup memory | its loop | multiply-adds in it | the loop's instructions a weight and pair |
|---|---|---|---|---|---|
| IQ4_NL gate (4 rows, 8 pairs a workgroup) | 154 | 8,704 B | 480 instructions | 224 `v_fmac`, 32 `v_fma_mix`, 32 `v_mul` | 1.9 |
| Q4_K gate (8 rows, 4 pairs) | 131 | 4,096 B | 1,158 | 520 `v_fmac`, 120 `v_fma_f32` (the weights) | 2.3 |

Each IQ4_NL weight is a level looked up (32 `global_load_b32` a loop: its constant table, which the
experts by expert still read from memory) and the block's scale multiplies a dot product of 8, so its
decoding is shared by 8 pairs; each Q4_K weight is a four-bit extraction, a conversion and a fused
multiply-subtract of its own (144 `v_bfe_u32`, 144 `v_cvt_f32_ubyte0`, 120 `v_fma_f32` a loop), shared
by 4 pairs, and a weight's value must be that multiply-subtract for the step's bits. The loops'
density differs by a fifth, the pairs' cost by 35 to 40% (0.95 to 0.98 us for 0.71). Taking the
extractions away (the mask from workgroup memory, 49 of 144 left, the same bits) made the kernel 1
to 2% faster (0.94 us for 0.95 and 0.96 on UD-Q4_K_XL, the read unchanged): the kernel does not wait
for its instructions. Backed out (`docs/negative-results.md`). Its 4 pairs a column are the measured
best of 4x8, 8x4, 2x8, 2x4 and 1x8 (above, "Speeds"); what else it waits for, its loads' order or the
workgroups a compute unit holds, was not found in this sitting. (It is the bytes: below, "6 pairs a
read".)

### The CPU's call of one K-quant expert

In a written pass a layer whose one expert the CPU computes waits 67 us for it on UD-Q4_K_M and 54 on
the IQ4_NL-experts file (`KEYHOLE_TIMES`'s table of the GPU's wait by layer, on 4d0280d), for experts 4 to 7% larger. `kbench kq` gives the
same gap outside the engine (calls of 1 to 10 experts of one input in 3 GB of locked RAM, the caller
spinning 250 us between two, the median of 150 calls a size): a call of one 52 to 58 us on
UD-Q4_K_M's Q4_K and Q5_K experts, 59 to 70 on its Q5_K and Q6_K ones (2.30 MB), 36 to 45 on the
IQ4_NL-experts file's (`kbench experts`); an expert more in a call costs at about RAM's rate on both
(29 to 34 us on 1.84 and 1.90 MB, a plain read of them 28.6 and 29.3; 25 to 29 on 1.77). So the excess is a call's, not its bytes': taking
a K-quant expert's rows one at a time (`KEYHOLE_KQ_ROWS=1`) or its down in 16 tasks as the IQ4_NL call
does, for 20, changed nothing (`docs/negative-results.md`). Not found.

### 6 pairs a read: the experts by expert's loop written out

A piece of 1,024 positions on UD-Q4_K_M has some 7,150 (expert, position) pairs a layer on the GPU;
at 4 pairs a column a layer reads an expert's 1.90 MB some 1,790 times, 3.4 GB, 6.3 ms at the card's
540 GB/s of the 7.0 the layer takes; the IQ4_NL-experts file's kernel serves 8 pairs a read (3.0 ms
of bytes in 5.2). The shapes of 8 pairs had lost in `kbench kqmany` (Q4_K 4x8 9.16 ms a layer for
4x4's 8.01) with half the bytes: they were bound by something else. `kbench isa many_q4k@4x8` says
what: at 4 pairs the driver writes the loop over a unit's 8 vec4 out by itself, at 6 and 8 it does
not, and then picks a unit's words by a run-time index (20 `v_cndmask` a vec4) and waits for each
vec4's inputs as they come (12 `s_waitcnt` a vec4); no registers spill (149 at 4x8, 131 at 4x4,
`many` 154).

The kernel's text now writes that loop out, a copy for each vec4 with its number a constant
(`kquant_kernels.rs` `unrolled`): the same operations in the same order, so the same bits. `kbench
kqmany` on UD-Q4_K_M's file, a layer of 1,024 positions (gate, up, the activation, down and the sum),
in one run:

| gate and up, down | 4x4 | 4x6 | 4x8 | before, 4x4 |
|---|---|---|---|---|
| IQ4_XS, Q5_K | 10.44 ms | **8.93** | 9.34 | 10.10 |
| Q4_K, Q5_K | 8.28 | **7.56** | 8.91 | 8.01 |
| Q5_K, Q6_K | 8.83 | **8.43** | 8.98 | 8.56 |

Written out, 4x8 takes 218 registers, and 4x6 is the fastest: the columns are now of up to 6 pairs
(`kquant_kernels::TE`; `KEYHOLE_KQ_UNROLL=0`: the loop and 4 pairs, as before). Every shape gave
the grid order's sums to the bit, and the engine's gates of the experts by expert keep their hashes:
UD-Q4_K_XL `c09200d20c5c058d`, UD-Q4_K_M `df8e07a8ebf5956c`, UD-IQ4_XS `891f4e9347a00485`
(`verify ... --vram-gb 9 --still --batch 46 --long 1 --scratch-from 1`); the `kquant` tests with
both fixtures.

In the engine (one build, `KEYHOLE_KQ_UNROLL=0` and not in turn, each run following the kept drawn
reply of the session-like prompt): UD-Q4_K_XL's experts by expert 0.89 to 0.92 us a pair for 0.95 to
0.98, 6.3 to 6.6 ms a piece's layer for 6.7 to 7.0; the read 906.5 and 920.8 tok/s for 894.5 and
897.2 (+1 to 3%); the written speed as before (94.40 and 95.99 for 94.37 and 93.24).
UD-IQ4_XS, the same way: 1.12 to 1.14 us a pair for 1.21 to 1.23, 8.3 to 8.7 ms a piece's layer for
9.0 to 9.4; the read 855.6 and 856.4 tok/s for 834.4 and 826.1 (+3%); the written speed as before
(103.43 and 104.63 for 105.19 and 104.09).

**IQ4_XS beyond its bytes.** At 6 pairs a column UD-IQ4_XS's experts by expert still take a layer
some 1.4 ms more than UD-Q4_K_M's Q4_K ones in `kbench kqmany` (8.93 ms for 7.56) for fewer bytes
(1.70 MB for 1.90). Its loop looks each weight's level up in the workgroup table one load at a time
(`kbench isa many_iq4xs@4x6`: 249 `ds_load_b32` and 244 `s_waitcnt` in the kernel, for Q4_K's
conversions with no loads). Each level picked instead from four words of signed bytes by the code's
bits (no memory, the same values and bits: `891f4e9347a00485` by expert, `ccedd55e2892fec9` a step)
gave 392 `v_cndmask` and 187 registers, and a layer of 9.41 ms for the table's 9.23 at 4x6 (10.80
for 9.44 at 4x8, UD-IQ4_XS's file, one run each): not kept (`docs/negative-results.md`).

## Not checked

- **The drafting head against the lab's on these files** (`engine mtp` needs the lab's check file of
  each); the head drafts and the model checks every draft, as for the other files.
- **The indexer at a budget of 8** on these files: its code is the other files', but it was not
  run. (`back` was run on UD-Q4_K_M on 2026-12-06: "Slots of each layer's size".)
- **Any of these files on tasks or in a session.**
- **Never waiting's distance from exact** on these files; every expert fits VRAM and RAM at 16 GB of
  RAM (the XL files of 2.58 MB experts at 17), so it stands in for none; nor never waiting on the XL
  files at all.
- **A long context**: every check here is under 1,400 positions; the speeds at a full context of
  262,144 were run with VRAM held to what a full context leaves, not with 262,144 positions read.
- **The session-like reply like for like** on files other than UD-Q4_K_M and UD-Q4_K_XL.
- **UD-Q8_K_XL**, whose fixed weights are BF16 and its experts Q8_0: about the 8-bit file.
- **llama.cpp on these files**: not run.
- **The AVX2 path on a CPU without AVX-512**: it was run here only, forced on a CPU that has
  AVX-512; its speed on another CPU is not known, nor the scalar path's (which did not finish
  `kqcore`'s runs of 2,000 products in a minute).
- **Rows side by side for five to eight inputs** (a prompt's batch): one row at a time as before.
