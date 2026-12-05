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
| the same without `--still` (88 experts moved) | the same picks, tokens and KL; h′ within 3.1e-6 | `21dc5e3f7572de96` |
| `--batch 46 --long 1 --scratch-from 1` (every expert on the GPU by expert, RAM's through the scratch) | the same picks, tokens and KL; h′ within 5.1e-6 | `df8e07a8ebf5956c` |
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

## Not checked

- **The drafting head against the lab's on these files** (`engine mtp` needs the lab's check file of
  each); the head drafts and the model checks every draft, as for the other files.
- **The indexer at a budget of 8 and `back`** on these files: their code is the other files', but
  they were not run.
- **Any of these files on tasks or in a session.**
- **Never waiting's distance from exact** on these files; every expert fits VRAM and RAM at 16 GB of
  RAM (the XL files of 2.58 MB experts at 17), so it stands in for none; nor never waiting on the XL
  files at all.
- **A long context**: every check here is under 1,400 positions, the speeds at a context of 32,768.
- **The session-like reply like for like** on files other than UD-Q4_K_M and UD-Q4_K_XL.
- **UD-Q8_K_XL**, whose fixed weights are BF16 and its experts Q8_0: about the 8-bit file.
- **llama.cpp on these files**: not run.
- **The AVX2 path on a CPU without AVX-512**: it was run here only, forced on a CPU that has
  AVX-512; its speed on another CPU is not known, nor the scalar path's (which did not finish
  `kqcore`'s runs of 2,000 products in a minute).
- **Rows side by side for five to eight inputs** (a prompt's batch): one row at a time as before.
