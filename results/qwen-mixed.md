# Mixing Qwen3.8-Flash-Next's 4-bit and 8-bit files

**Status:** What the distance between the model's 4-bit and 8-bit files comes from (2026-11-27), the engine switch that runs the 4-bit file with the 8-bit file's always-used tensors (`KEYHOLE_FIXED8`), its gate and cost, and what a mix of 8-bit experts would give. Whether the mix answers better is left to tasks: none was run. Numbers of the day: [now.md](now.md).

2026-11-27. The model has two files from the same publisher: the 4-bit one that the engine runs (IQ4_NL experts,
102 GB) and the 8-bit one (Q8_0 experts, 163 GB), whose output the 4-bit file's is far from (`results/qwen-q8.md`:
the same top token at 234 and 226 of 249 positions of the two kept replies, KL 8.0e-2 and 3.7e-2). The two files
differ only in the tensors the 4-bit file holds in IQ4_NL: the experts, and 100 small tensors every token uses. This
record says which of the two the distance comes from, what the engine needed to run the 4-bit file with the 8-bit
file's always-used tensors (`KEYHOLE_FIXED8`, the launcher word `qwen-fixed8`), its gate and what it costs, and
how close a mix of experts gets and what that would cost in speed.

`MAIN`, `C`, `E`, `PYCPU`, `MFLASH`, `MQ8`, `WARMQ` as in `results/README.md`; and

```
F8=$C/qwen-fixed8/Qwen3.8-Flash-Next-fixed-Q8_0.gguf    # the 8-bit file's always-used tensors, alone (below)
D=$C/mixed-bits                                          # this record's runs and routing
```

## In short

1. **The distance is in the always-used tensors, not in the experts.** The 4-bit file's experts with the 8-bit
   file's always-used tensors are 2.3e-2 (code) and 1.7e-2 (prose) in KL from the 8-bit file's exact output, with
   the same top token at 242 and 240 of 249 positions; the 4-bit file is 7.9e-2 and 3.8e-2 there, at 234 and 226.
   The other way round, the 8-bit experts with the 4-bit file's always-used tensors stay almost as far as the
   4-bit file: 6.7e-2 and 3.0e-2, at 232 and 232. Those tensors are 0.20 GB in 4 bits and 0.38 GB in 8.
2. **`KEYHOLE_FIXED8` runs the 4-bit file with them**, read from a file of 0.38 GB copied once out of the 8-bit
   file (`lab/qfixed8.py`); the engine does not need the 8-bit file to run. Its gate against the lab's 32-bit
   reference of the same mix: all 2,208 picks the same, KL 3e-9 (`ea412485abac5386`). Unset, both files' gates
   give their hashes of record. **It costs no speed beyond a pair's noise** (the GPU reads 0.18 GB more a token:
   0.2 ms) and 50 to 62 experts of VRAM, and it gives the distances above from the 4-bit side. **Never waiting with
   it (`qwen-fixed8`) is nearer the 8-bit file than exact on the 4-bit file is**: 3.5e-2 and 2.5e-2, where 4-bit
   exact is 8.2e-2 and 3.8e-2 in the same jobs. With the drafting head its gate holds too (`988cdcb6b7e7df73`),
   and the head keeps more of its drafts (143 of 149 for 137 of 144). At a context of 131,072 it costs 61 experts
   never waiting and 101 exact with the head. The file comes from the publisher's 8-bit file by 51 range requests
   (`--fetch`), the same bytes as the copy: the mode needs the 4-bit file and 0.38 GB, not 163 GB.
3. **Experts in 8 bits are the dearer and smaller part.** With the always-used tensors in 8 bits, 1,715 experts in
   8 bits (what VRAM holds of them), chosen by the engine's worth rule before the reply, take the distance from
   2.3e-2 to 1.5e-2 (code) and from 1.7e-2 to 0.9e-2 (prose). By a replay of recorded routing, the hot set in 8
   bits would hold 36 to 56% of the picks and cost 15 to 21% of the written speed.
4. **What to build**: `KEYHOLE_FIXED8` first (in this branch); then, if anything, the hot set in 8 bits; no
   8-bit experts in RAM (below, "What to build").

## Two switches, both off unless set

**`KEYHOLE_MIX`, for measuring.** `KEYHOLE_MIX=OTHER.gguf KEYHOLE_MIX_TAKE=fixed|experts|fixed,experts
[KEYHOLE_MIX_KEEP=IDS.bin]` runs the 8-bit file with parts of the 4-bit file taken in (`engine/src/store.rs`,
`mix`). `fixed`: the tensors but the experts that the two files pack otherwise, read from the 4-bit file and
computed by the product of their packing (`gguf::Gguf::take`, `qwen4.rs`). `experts`: every expert but those
`KEYHOLE_MIX_KEEP` lists (u32 ids, layer × 512 + expert) is read from the 4-bit file and widened on its way into
place (`mxfp4::widen`): an IQ4_NL block is an fp16 scale and 32 codes into a table of signed bytes, so the Q8_0
block with the same scale and each code's level as its byte holds the same 32 weights, and the Q8_0 products take
the same steps on them as the IQ4_NL ones (`cargo test`'s `widened_iq4_nl_is_the_same_weights_in_q8_0`: the same
bits on the CPU). Everything after the read is the 8-bit file's own path. No new approximation: each weight is
one of the two files'.

Its proof, the 8-bit file with every tensor of the 4-bit file's packing taken in, against the lab's reference of
the 4-bit file (one rig job):

```
KEYHOLE_MIX=$MFLASH KEYHOLE_MIX_TAKE=fixed,experts $E verify $MQ8 $C/qwen-engine/warm-wiki-300.bin $C/model-check-qwen.bin --vram-gb 9 --still
# KEYHOLE_MIX: 100 tensors but the experts from ...IQ4_NL-00001-of-00002.gguf, as it packs them
# KEYHOLE_MIX: 24576 experts of 24576 from ... (IQ4_NL, widened to Q8_0), 0 of this file's
# loaded in 18.3 s: 1723 experts in VRAM, room for 3820 in RAM (locked)
#   routing: all 2208 picks of 10 experts are the same
#   next token: KL from the reference 1.3e-9 on average, same top token at 46 of 46 positions
#   logits and h' hash to 913b395c01e3db54
```

The 4-bit file's own gate gives KL 1.3e-9 too: through the 8-bit file's sizes and kernels, the 4-bit file's
weights give the 4-bit file's output.

**`KEYHOLE_FIXED8`, to use.** `KEYHOLE_FIXED8=FILE` takes every tensor FILE holds in place of the model file's
(`qwen4.rs`, `open_with`); FILE is what `lab/qfixed8.py` copies out of the 8-bit file. The engine stops at the load
if FILE holds a tensor the model does not have, or an expert. Below, "The 4-bit file with the 8-bit file's
always-used tensors".

## Where the distance comes from

The two kept replies of `results/qwen-q8.md` (250 tokens each, written by the 4-bit file in exact mode: code after
the 1,354-token code prompt, prose after the 46-token one), followed on the 8-bit file with a part of the 4-bit
file taken in, and held against the 8-bit file's own exact run of the same tokens (`$C/q8-file/q8-follow-*.bin`).
One rig job a row, the two texts in turn:

```
bash $D/follow.sh x4 experts       # the 4-bit experts, the 8-bit file's always-used tensors
bash $D/follow.sh x8f fixed        # the 8-bit experts, the 4-bit file's always-used tensors
#   = KEYHOLE_MIX=$MFLASH KEYHOLE_MIX_TAKE=WHAT $E run $MQ8 $WARMQ PROMPT --ctx 32768 --ram-gb 24 --follow $C/q8-file/q8-follow-TEXT.bin --save ... --learn ...
$PYCPU -I lab/qmixed.py compare $C/q8-file/q8-follow-code.bin RUN.bin ...     # both ways, and the near ties
```

| against the 8-bit file's exact output | code: the same top token; KL(8-bit ‖ run); KL(run ‖ 8-bit) | prose: the same |
|---|---|---|
| **the 4-bit file** (`results/qwen-q8.md`, again by `qmixed.py compare`) | 234 of 249; 7.92e-2; 8.04e-2 | 226 of 249; 3.77e-2; 3.74e-2 |
| **the 4-bit experts, the 8-bit file's always-used tensors** | **242 of 249; 2.27e-2; 2.69e-2** | **240 of 249; 1.73e-2; 1.73e-2** |
| the 8-bit experts, the 4-bit file's always-used tensors | 232 of 249; 6.66e-2; 7.13e-2 | 232 of 249; 3.02e-2; 2.92e-2 |

- **The always-used tensors carry most of the distance**: 71% of the 4-bit file's KL on code and 54% on prose
  goes with them, and two thirds of the positions with another top token (15 to 7, 23 to 9). Of the positions
  that still differ, the 8-bit file's top token leads its second by more than 0.3 nats at 3 of 7 and 3 of 9
  (the 4-bit file's: 9 of 15, 10 of 23).
- **The 4-bit experts alone are about as far from the 8-bit file as never waiting is from exact** (1.5e-2 and
  2.7e-2 on the same replies, `docs/modes.md`).
- The two parts do not add: 2.27e-2 and 6.66e-2 make 8.9e-2 where the 4-bit file is 7.9e-2.
- **The second row rests on widened experts** (`KEYHOLE_MIX_TAKE=experts`): the 8-bit file's path computes the
  4-bit file's weights, which the full mix's gate above holds to 1.3e-9, but no run of this row was held against
  a reference of its own. The same distance came again from the 4-bit side, where nothing is widened (below,
  "What it gives and costs": 2.27e-2 and 1.73e-2), and the two runs against each other are 249 of 249 and KL
  3.1e-12 (code), 4.8e-13 (prose): what a run of the same file gives against itself (`results/qwen-q8.md`: 5.4e-12,
  6.4e-13). The third row widens nothing.
- Against the 4-bit file's own exact output, the first mix is 4.35e-2 and 3.26e-2 away (239 and 230 of 249):
  these 100 tensors move the output further than any of the engine's modes does.

## The 4-bit file with the 8-bit file's always-used tensors

**The tensors.** Every tensor that the two files pack otherwise, but the experts: the second mixer's
`hc_ffn_down_inject` (10,240 × 324) and `hc_ffn_up` (320 × 10,240) of each of the 48 layers, the output mixer's
`output_hc_down` and `output_hc_up`, the n-gram layer's `ple_key` and `ple_value`. Every token reads all of them.

**The file**, made once (one rig job of a few seconds: it reads 0.38 GB of the 8-bit file):

```
$PYCPU -I lab/qfixed8.py $MQ8 $MFLASH $F8
# ...Qwen3.8-Flash-Next-fixed-Q8_0.gguf: 100 tensors, 378,101,760 bytes of weights, 378,108,576 bytes in all; SHA-256 63337a727792a2d1bc2a5aa950f2aeb0be87a861461a548b92b1e5cfda42541b
# of Qwen3.8-Flash-Next-Q8_0-00002-of-00002.gguf: 50 runs of bytes, 378,101,760 bytes, from byte 108,864 to 161,938,441,024
```

A GGUF of those 100 tensors alone, as the 8-bit file holds them, and one key naming the file they came from.
**Without the 8-bit file** they are 50 runs of bytes of its second part, 378,101,760 bytes in all (the output
mixer's two tensors, each layer's two side by side, the n-gram layer's two). `--fetch` takes the shard's first
128 KiB (its table) and those 50 runs from the publisher's file by HTTP range requests, at the revision this project
used, and writes the same GGUF from them: 0.38 GB where the whole file is 163 GB. Once, in a rig job:

```
RATE=40 $PYCPU -I lab/qfixed8.py --fetch $MFLASH $C/qwen-fixed8/fetched/Qwen3.8-Flash-Next-fixed-Q8_0.gguf
# ...: 100 tensors, 378,101,760 bytes of weights, 378,108,576 bytes in all; SHA-256 63337a727792a2d1bc2a5aa950f2aeb0be87a861461a548b92b1e5cfda42541b
# fetched 378,232,832 bytes in 51 requests in 116.3 s (3.3 MB/s) from https://huggingface.co/ggml-org/Qwen3.8-Flash-Next-GGUF/resolve/a3e717e66206086bffa2be26abbbf22e84e93f36/Qwen3.8-Flash-Next-Q8_0-00002-of-00002.gguf
# the same file as the copy from the 8-bit file (its SHA-256)
cmp $F8 $C/qwen-fixed8/fetched/Qwen3.8-Flash-Next-fixed-Q8_0.gguf      # the same bytes
```

It asks each reply for the range it asked for (status 206 and the same Content-Range) and stops before reading a
body that is not; it sends the file's address and the ranges and nothing else; and it stops with an error if the
file it wrote does not have the SHA-256 of the copy.

**The gate.** The lab's 32-bit reference with the same tensors (`lab/qwen4.py run ... --fixed8 FILE`: it reads the
tensors FILE holds from it, each by its own type), on the gate's 46 tokens of prose, and the engine held against it:

```
$PYCPU -I lab/qwen4.py run $MFLASH engine/fixtures/qwen-ref-prose-tokens.json $C/qwen-fixed8/prose-fixed8 110 --fixed8 $F8    # one rig job: 59 s
$PYCPU -I lab/qwen4.py model-check $C/qwen-fixed8/prose-fixed8 $C/qwen-fixed8/model-check-fixed8.bin                          # 90,955,088 bytes
KEYHOLE_FIXED8=$F8 $E verify $MFLASH $C/qwen-engine/warm-wiki-300.bin $C/qwen-fixed8/model-check-fixed8.bin --vram-gb 9 --still [--batch 46]
```

| the check | result |
|---|---|
| a token at a time | `KEYHOLE_FIXED8: 100 tensors from ...`; 3,255 experts in VRAM; all 2,208 picks the same; KL -3.3e-9 (two nearly equal distributions in f32: its size is the gates' usual 1e-9); the same top token at 46 of 46; hash `ea412485abac5386` |
| as one batch of 46 | the same numbers and hash, `ea412485abac5386` |
| the 4-bit file's gate, unset, this build | 3,255 experts in VRAM; all 2,208 picks; KL 1.3e-9; `f6619eb5c28cdb77` |
| the 8-bit file's gate, unset, this build | 1,723 experts in VRAM; all 2,208 picks; KL 1.0e-9; `c275fb8359f772a7` |
| `cargo test` | 118 passed: one more than without the change, the widening against IQ4_NL's products |

`--vram-gb 9` pins 3,255 experts with the switch too: at the gate's context of 64 VRAM has room for the 0.18 GB
beside the pin.

**What it gives and costs.** The two kept replies, each in one rig job: the 4-bit file as it is, then with the
switch; exact, then never waiting (`qwen`'s flags, and with the switch `qwen-fixed8`'s), each run held against the
8-bit file's exact output on the same tokens. A cell is without; with the switch.

```
bash $D/wave2.sh exact-code,exact-prose,nowait-code,nowait-prose      # four rig jobs
#   = [KEYHOLE_FIXED8=$F8] KEYHOLE_TIMES=1 $E run $MFLASH $WARMQ PROMPT --ctx 32768 --ram-gb 24 [--no-wait 0] --follow $C/q8-file/q8-follow-TEXT.bin --save ...
```

| | exact, code | exact, prose | never waiting, code | never waiting, prose |
|---|---|---|---|---|
| experts in VRAM at the load | 3,349; 3,299 | 3,691; 3,629 | 3,375; 3,313 | 3,689; 3,629 |
| against the 8-bit file: the same top token of 249; KL(8-bit ‖ run) | 234, 8.23e-2; **242, 2.27e-2** | 226, 3.77e-2; **240, 1.73e-2** | 234, 8.85e-2; **242, 3.50e-2** | 227, 4.66e-2; **233, 2.48e-2** |
| written | 21.24; 22.65 tok/s | 19.78; 18.76 | 39.88; 39.00 | 36.75; 36.18 |
| read (the prompt: 1,354 or 46 tokens) | 134.4; 134.3 tok/s | 31.9; 32.8 | 124.7; 125.9 | 32.9; 32.5 |
| the GPU's clock, the layers up to their picks | 9.97; 10.14 ms a token | 9.62; 9.82 | 10.02; 10.20 | 9.67; 9.88 |
| against the 4-bit file's kept exact run: the same top token; KL(4-bit ‖ run) | (itself); 239, 4.35e-2 | (itself); 230, 3.26e-2 | 242, 1.56e-2; 237, 4.48e-2 | 238, 1.62e-2; 235, 3.47e-2 |

```
$PYCPU -I lab/qmixed.py compare $C/q8-file/q8-follow-code.bin $D/exact-code-plain.bin $D/exact-code-fixed8.bin $D/nowait-code-plain.bin $D/nowait-code-fixed8.bin
$PYCPU -I lab/qmixed.py compare $C/qwen-engine/lead-exact-code-250.bin $D/nowait-code-plain.bin $D/nowait-code-fixed8.bin $D/exact-code-fixed8.bin
$PYCPU -I lab/qmixed.py compare $D/x4-code.bin $D/exact-code-fixed8.bin          # the widened mix against the product: 249 of 249, 3.1e-12
(and the same for prose)
```

- **From the 4-bit side the distance is the first mix's to the digit** (2.27e-2 and 1.73e-2): these runs read no
  widened expert, and they are the ones `qwen-fixed8` stands on.
- **Never waiting with the switch is nearer the 8-bit file than either exact mode of the 4-bit file**: 3.50e-2
  and 2.48e-2, where exact without it is 8.23e-2 and 3.77e-2 and never waiting without it 8.85e-2 and 4.66e-2.
- **The speed is the same within a pair's noise.** Written exact: +1.4 and -1.0 tok/s; never waiting: -0.9 and
  -0.6 tok/s (2.2% and 1.6%), one pair each. What does not vary between runs is the GPU's part before the picks:
  0.17 to 0.21 ms a token more, the 0.18 GB more that every token reads, 0.4% of an exact token and 0.8% of a
  never-waiting one. The rest of each difference is in the drive's and the CPU's parts, which move by 1 to 2 ms
  between runs of the same thing (`results/README.md`, "How far a timing can be trusted").
- **50 to 62 experts fewer in VRAM** at the load, as 0.18 GB would say (65).
- **It moves the output away from the 4-bit file's exact one**, towards the 8-bit file's: never waiting with the
  switch is 4.48e-2 and 3.47e-2 from 4-bit exact where never waiting without it is 1.56e-2 and 1.62e-2. Which of
  the two files answers better is not known: no task was scored with either.
- The exact runs here are not the kept ones: without `--still` the hot set moves, and the 4-bit file's own run
  is 8.23e-2 from the 8-bit file where the kept run was 7.92e-2.

**With the drafting head** (`qwen-exact`'s, `--head MTP`, MTP = the head's file of `docs/setup.md`, step 4). Its gate,
the head drafting while the gate's 46 tokens are written, pieces short:

```
[KEYHOLE_FIXED8=$F8] $E verify $MFLASH $C/qwen-engine/warm-wiki-300.bin CHECK --vram-gb 7 --still --steps 46 --batch 1024 --ctx 2048 --head MTP
#   CHECK: $C/model-check-qwen.bin unset, $C/qwen-fixed8/model-check-fixed8.bin with the switch; one rig job for both
```

| | unset | `KEYHOLE_FIXED8` |
|---|---|---|
| experts in VRAM | 2,531 | 2,531 |
| the 46 tokens | 18 passes; 30 drafts made, 28 kept | 18 passes; 31 drafts made, 28 kept |
| against the lab's reference (its own for the mix) | all 2,208 picks; KL 1.3e-9; 46 of 46 | all 2,208 picks; KL -3.3e-9; 46 of 46 |
| hash | `f1cf5e16b255d9c3` (of record) | **`988cdcb6b7e7df73`** |

The pair, exact with the head, the code prompt and 200 tokens written, each its own text (one rig job; and the
same at a context of 131,072, below):

```
[KEYHOLE_FIXED8=$F8] KEYHOLE_TIMES=1 $E run $MFLASH $WARMQ $C/qwen-engine/code.bin --ram-gb 24 --ctx 32768 --head MTP --tokens 200 --batch 1024
```

| exact with the head | without | with the switch |
|---|---|---|
| experts in VRAM at the load, a context of 32,768 | 2,629 | 2,567 |
| passes; tokens a pass; drafts kept | 63; 3.17; 137 of 144 (95.1%) | **57; 3.51; 143 of 149 (96.0%)** |
| written | 25.26 tok/s | 26.74 tok/s |
| the prompt, 1,354 tokens in pieces of 1,024 | 14.8 s (91.3 tok/s) | 15.7 s (86.4 tok/s) |
| at a context of 131,072: experts at the load (of them staying when the context is full) | 2,358 (35) | 2,257 (0) |
| at 131,072: passes; drafts kept; written; the prompt | 63; 137 of 144; 25.97 tok/s; 14.8 s | 57; 143 of 149; 25.47 tok/s; 15.8 s |

- **The head drafts a little better against the changed tensors**: on its own text, 143 of 149 drafts kept where
  the 4-bit file keeps 137 of 144, and 6 passes fewer for 200 tokens. One text, one run each, at both contexts the
  same (each file writes the same text at both). The head was made beside the model's own weights, which the 8-bit
  tensors are nearer to.
- Written: +1.5 tok/s at 32,768, -0.5 at 131,072. The prompt read 0.9 and 1.0 s slower with the switch in both
  pairs, which no pair without the head showed (10.1 and 10.1 s, 134 tok/s, and at 131,072 never waiting 11.0 for
  9.9 s): not explained.

**At a context of 131,072**, where sessions run (one rig job each pair):

```
[KEYHOLE_FIXED8=$F8] KEYHOLE_TIMES=1 $E run $MFLASH $WARMQ $C/qwen-engine/code.bin --ram-gb 24 --ctx 131072 --no-wait 0 --follow $C/q8-file/q8-follow-code.bin
```

| never waiting, the kept code reply | without | with the switch |
|---|---|---|
| experts in VRAM at the load (of them staying when the context is full) | 3,267 (963) | 3,206 (902) |
| against the 8-bit file | 232 of 249, 8.42e-2 | 241 of 249, 2.73e-2 |
| written; the prompt | 39.03 tok/s; 123.2 tok/s | 41.46; 136.2 |

- **Never waiting, the switch costs 61 experts at 131,072**, as at 32,768 (62).
- **Exact with the head it costs 101** (2,358 to 2,257), more than the 0.18 GB alone would (65; where the other
  36 went was not looked into), and what would stay in VRAM once the context is full goes from 35 experts to
  none. The load fits as before and writes as fast (above).

## Experts in 8 bits: how close, and what it costs

Kept short: the always-used tensors settled the main question, and the experts are the dearer part.

**How close.** With the 8-bit file's always-used tensors, the experts the engine would hold in 8 bits and every
other one in 4 (`KEYHOLE_MIX_TAKE=experts KEYHOLE_MIX_KEEP=SET`). The set is chosen as the engine keeps RAM: over the
launchers' warm-up and the prompt (what the engine has read when it starts to write, never the reply), a use counts
1 and fades to half in 400 tokens, and an expert is worth (1 + count)² / (1 + tokens since its last use); the most
worthy are in 8 bits (`lab/qmixed.py sets`; the code prompt's routing from the recording of the same prompt, the
prose prompt's from the first run above). Its share is of the reply's own picks (`share`, from each run's `--learn`).

```
$PYCPU -I lab/qmixed.py sets $D/routing/reply-picks.bin 1354 $D/set-code 860,1715,2861,4007
$PYCPU -I lab/qmixed.py sets $D/x4-prose-picks.bin 46 $D/set-prose 860,1715,2861,4007
bash $D/follow.sh m1715 experts $D/set-code-1715.bin $D/set-prose-1715.bin          # one rig job
```

| experts in 8 bits | of the reply's picks, code; prose (by their places' weight) | code: the same top token; KL(8-bit ‖ run) | prose |
|---|---|---|---|
| none | 0; 0 | 242 of 249; 2.27e-2 | 240 of 249; 1.73e-2 |
| 1,715: VRAM's room for them | 54.8%; 28.4% (59.3%; 30.7%) | 241 of 249; 1.47e-2 | 242 of 249; 9.31e-3 |
| all: the 8-bit file | 100% | 249 of 249; 0 | 249 of 249; 0 |

The 1,715 row rests on widened experts as the first mix does (above, "Where the distance comes from"); its first
row is the same distance from the 4-bit side. The sets of 860, 2,861 and 4,007 were made (41.2%, 65.2% and 71.9%
of the code reply's picks; 18.2%, 39.1% and 47.1% of prose's) and not run. A third of the remaining distance on code and a half on prose went with the first
1,715; how the rest falls with the share is not measured.

**What it costs.** A replay of recorded routing (`lab/qmixed.py replay`: `lab/qahead.py`'s holdings, the store's
way, with the set pinned: its first experts in VRAM, the rest in RAM, the remaining room of each tier in 4-bit
experts kept by today's rules; a miss read from the 4-bit file), on the code reply's 250 written tokens and on the
four recorded texts of `results/qwen-ahead.md` (copied into `$D/routing/`; prompts of 1,000, the reply's 1,354,
then 1,000 written). The clock: the GPU's fixed part, a VRAM expert's and a CPU expert's time by packing
(`results/qwen-q8.md`: 5.4 and 11.85 us, 43.85 and 87.1 us), and for each layer that misses n experts a wait of
FIXED + n × the expert's MB × PER_MB. `qahead`'s drive is the earlier fit (0.23 ms and 0.47 ms a 4-bit expert);
`fitted` takes FIXED, PER_MB and the GPU's fixed part from the two files' measured code replies: 1.34 ms a layer
that waits, 0.17 ms a 4-bit expert (0.32 an 8-bit one), 10.25 ms. Today's drive is slow to a lone read and fast to
many at once.

```
$PYCPU -I lab/qmixed.py $D replay reply 250                         # 90 s, one thread, no rig
$PYCPU -I lab/qmixed.py $D replay python,prose,chat,reply 1000      # 7 minutes
```

| the code reply, 250 tokens | in 8 bits | reads a token | `qahead`'s clock | `fitted` | measured |
|---|---|---|---|---|---|
| the 4-bit file (VRAM 3,310, RAM 8,642) | 0 | 22.8 | 29.6 tok/s | 23.3 tok/s | 21.59 tok/s, 20.3 reads |
| the 8-bit file (1,715, 4,584) | all | 55.8 | 11.2 | 11.5 | 11.26, 57.3 reads |
| 8-bit fixed tensors, no 8-bit experts (VRAM 3,239) | 0 | 22.9 | 29.4 | 23.2 | |
| 860 of the set in VRAM (VRAM 1,615 more in 4 bits) | 40.3% | 23.5 | 27.3 | 21.8 | |
| 1,715 in VRAM (no 4-bit expert there) | 54.0% | 25.6 | 24.9 | 20.1 | |
| 1,715 in VRAM, 1,146 in RAM | 64.5% | 31.1 | 22.0 | 17.9 | |
| 1,715 in VRAM, 2,292 in RAM | 71.4% | 37.6 | 19.8 | 16.1 | |
| 1,146 in RAM, none in VRAM | 46.0% | 26.1 | 19.0 | 16.0 | |

The clock is fitted on the first two rows, so they say little of it; `qahead`'s drive, fitted on another day's, is
37% fast on the 4-bit file (today's drive gave a lone read half of what it gave then: `results/qwen-ahead.md`).
Held out, on the prose reply (its routing from the runs above), the fitted clock gives 21.0 tok/s for the 19.00
measured on the 4-bit file and 9.8 for 9.36 on the 8-bit one: the drive's part within a millisecond (26.3 ms for
26.5, 65.0 for 64.2), the CPU's short by 4.5 and 6 ms (2 ms on code). So it is 2 to 11% fast, most of it in the
CPU's part, and in the same direction for every row.

```
$PYCPU -I lab/qmixed.py $D check $D/routing/reply-picks.bin:0:1604 $D/x8f-code-picks.bin $D/x4-prose-picks.bin $D/x8f-prose-picks.bin
```

Over 1,000 written tokens (`fitted`; reads a token in brackets):

| | python | prose | chat | reply |
|---|---|---|---|---|
| no 8-bit experts | 25.5 tok/s (16.3) | 26.6 (15.3) | 18.8 (28.6) | 21.5 (24.8) |
| 860 in VRAM | 12.5% in 8 bits, 23.2 tok/s | 33.0%, 23.7 | 16.5%, 17.3 | 24.8%, 19.7 |
| 1,715 in VRAM | 19.3%, 19.3 | 44.1%, 21.2 | 25.3%, 15.4 | 36.5%, 17.4 |
| 1,715 in VRAM, 1,146 in RAM | 27.9%, 16.9 | 55.9%, 18.4 | 33.8%, 13.6 | 47.4%, 15.4 |
| the 8-bit file | 10.9 (57.8) | 10.9 (55.2) | 8.5 (89.7) | 10.0 (69.7) |

- **The best split for a speed is VRAM first.** For each speed, the most picks in 8 bits come from the set in VRAM;
  an 8-bit expert in RAM costs the CPU twice a 4-bit one's time and RAM 1.9 times its room, and gives fewer picks
  for the speed lost (46.0% at 16.0 tok/s from RAM, 64.5% at 17.9 from VRAM and RAM).
- **A set chosen before the reply holds less as the text goes on**: 54% of the code reply's first 250 tokens, 37%
  of the first 1,000; on the other texts 19 to 44% for VRAM's room. A pinned set cannot follow the text.
- **The hot set itself in 8 bits follows it**: VRAM's room (1,715) kept by the hot set's rules as they are (the
  plan, the prompt's trades, two moves a token), RAM's 8,642 and the misses in 4 bits. It holds 55.9% of the code
  reply's picks at 19.7 tok/s, and over 1,000 tokens 43.8%, 48.0%, 35.6% and 45.8% (python, prose, chat, reply)
  at 20.6, 21.1, 15.7 and 17.7 tok/s, where no 8-bit experts give 25.5, 26.6, 18.8 and 21.5: **15 to 21% slower
  for 36 to 56% of the picks.** A move or a trade then reads the expert's 8-bit copy from the drive (5.2 MB, not
  waited for; the replay does not charge it, nor the prompt's trades, about 2,000 experts after a long prompt).
- At VRAM's room in 8 bits, measured with a set chosen before the reply (above), that removes a third (code) to a
  half (prose) of the distance that the 8-bit always-used tensors leave.

```
$PYCPU -I lab/qmixed.py $D hot      # the hot set in 8 bits; 2 minutes, one thread
```

## What to build

1. **`KEYHOLE_FIXED8` and the word `qwen-fixed8`** (this branch). It should give the distances above
   (2.3e-2 and 1.7e-2 from the 8-bit file in exact mode) at the speed of the file it runs, for 0.38 GB of disk
   and 0.18 GB of VRAM (about 65 experts fewer there). It failed if a pair of runs shows a speed apart by more than
   its noise, or if never waiting with it is not nearer the 8-bit file than exact on the 4-bit file is today.
   Whether it answers better is for tasks to say: no task was run.
2. **Then, if anything, the hot set from the 8-bit file**: VRAM's experts read in 8 bits, RAM's and the drive's
   in 4, the hot set's rules as they are (the store holds two packings; the kernels of both exist). By the numbers
   above: 36 to 56% of the picks in 8 bits for 15 to 21% of the written speed, and a third to a half of the
   remaining distance. It failed if the engine holds less than a third of the picks in 8 bits, or loses more than
   a fifth of the speed. Not worth building before step 1 is judged on tasks: what it removes is less than never
   waiting's own distance from exact.
3. **Not**: 8-bit experts in RAM, or a fixed set. They cost more speed for fewer picks than VRAM's (above).

## Not tested

- **Quality.** No task was answered with any of these mixes; every distance is on two kept replies of 250 tokens,
  teacher-forced on the 4-bit file's tokens, one run each.
- The expert sets of 860, 2,861 and 4,007 on the engine; a set that follows the text (moves into an 8-bit hot set)
  on the engine or in the replay.
- The replay's 8-bit routing: the pure 8-bit file's replay takes the 4-bit file's routing (it has no recording of
  its own; the engine read 57.3 experts a token where the replay counts 55.8).
- `KEYHOLE_FIXED8` with `KEYHOLE_LEND`, with pictures, in a session of Claude Code (two sessions in the app
  ran after: `results/client.md`, "Three more sessions in the app, and the first shed in one"); never
  waiting with the switch at 131,072 on prose; why the prompt read 6% slower with the head and the switch.
- No control was run.
