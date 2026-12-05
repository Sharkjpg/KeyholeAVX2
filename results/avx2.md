# The CPU's kernels with AVX2: the same bits, 3 to 5% slower on the reference PC

**Status:** measured on 2026-12-05, one rig job at a time on the PC of `rig.json` (a Ryzen 7 7800X3D,
which has AVX-512), with the AVX2 path forced by `KEYHOLE_SIMD=avx2`. No processor without AVX-512
was tried: what the path gives on one (most Intel desktop processors, AMD's before Zen 4) is not
measured. No control was run.

Variables as in [README.md](README.md), and:

```
MQ4E=$MAIN/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002.gguf   # Qwen4-35B-A3B with its experts in IQ4_NL (qwen4-35b.md)
HEADQ=$MAIN/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf                            # its head in 4 bits
HEAD=$MAIN/models/Qwen3.8-Flash-Next-GGUF/mtp-Qwen3.8-Flash-Next-Q4_0.gguf                   # Flash-Next's head
F=engine/fixtures
```

## What runs where

The engine chooses once, at the first product (`engine/src/simd.rs`): AVX-512 (F and BW, with F16C)
where the processor has it, else AVX2 with FMA and F16C, else plain code one weight at a time.
`KEYHOLE_SIMD=avx2` or `KEYHOLE_SIMD=scalar` lowers the choice, so that a PC with AVX-512 can run and
check the other paths; any other value, or none, leaves it.

| Kernel | AVX-512 | AVX2 |
|---|---|---|
| The experts' products in IQ4_NL (`mxfp4.rs`, `many_avx512`, `many_avx2`): Flash-Next's 4-bit file, Qwen4-35B-A3B's 4-bit experts | as before | new, the same bits |
| The same in Q8_0 (`q8_avx512`, `q8_avx2`): the 8-bit files | as before | new, the same bits |
| The most likely token (`sampling.rs`, `most_likely`) | as before | the same fold built for AVX2: a largest value, the same token on every path |
| The 3-bit form of `--small-ram` (`pack3`, `gemv3_many`) | as before (it needs AVX-512 VL and VBMI too) | none: plain code. Only `engine check --small-ram` uses it; neither Qwen model loads it |

**Why the bits are the AVX-512 kernel's.** The AVX-512 kernel keeps 16 lanes a vector: lane k adds,
block by block, `fma(fma(lo_k, x_k, hi_k * x_(16+k)), scale, acc_k)`, where lo_k and hi_k are the
levels of the block's weights k and 16 + k as floats, then adds the 16 lanes by
`_mm512_reduce_add_ps`, which core::arch writes as lane i plus lane i + 8, then i plus i + 4, then i
plus i + 2, then the two left. The AVX2 kernel holds the same 16 lanes as two vectors of 8 (lanes 0
to 7 and 8 to 15), computes each lane by the same operations on the same values (its levels come
from a byte shuffle of the table and a widening, which give the same integers as floats as the
AVX-512 kernel's float lookup; the scale through the same F16C conversion), and adds the 16 in the
same tree (`sum16`). So every result has the same bits, and the gates print the same hashes. It
takes 4 vectors at a time where the AVX-512 kernel takes 8 (two accumulators each, and 16 registers);
each vector's result does not depend on how many go together.

## The checks

- `cargo test --release --offline --manifest-path engine/Cargo.toml`: 153 passed, 0 failed. Its
  `avx2_kernels_give_the_avx512_bits` runs on any processor with AVX2, whatever `KEYHOLE_SIMD` says:
  `sum16` against `_mm512_reduce_add_ps` on 10,000 random vectors of 16 lanes whose magnitudes run
  from 2^-20 to 2^19, the same bits every time; and each AVX2 kernel on 1 to 8 vectors at once, on
  random rows of 2,560 and 640 columns in both packings (fp16 scales of the files' range, every 16th
  block's a subnormal and every 64th zero), within 1e-5 of the largest output of the scalar
  reference and to the bit the AVX-512 kernel's.
- `KEYHOLE_SIMD=avx2 kbench kernel`: "every variant gives mxfp4.rs's bits on 64 rows of gate and 256
  of down", the variants being the AVX-512 kernels kbench keeps.
- The gates, each command run without the switch and then with `KEYHOLE_SIMD=avx2`, back to back in
  one rig job:

| Gate | Command | AVX-512 | AVX2 |
|---|---|---|---|
| Qwen4-35B-A3B, experts in 4 bits | `$E verify $MQ4E $C4/warm-wiki-300.bin $C4/iq4/model-check-prose.bin --vram-gb 9 --still` (5,086 experts in VRAM) | all 1,840 picks the same, the same top token at 46 of 46, KL 1.3e-9, `7b1ae35bde8da98a` | the same, `7b1ae35bde8da98a`; with `--batch 46` too |
| Flash-Next, 46 tokens | `$E verify $MFLASH $F/qwen-warm-wiki-300.bin $C/model-check-qwen.bin --vram-gb 9 --still` (3,255 experts in VRAM) | all 2,208 picks, KL 1.3e-9, `f6619eb5c28cdb77` | the same, `f6619eb5c28cdb77` |
| Flash-Next, a budget of 8 positions | `$E verify $MFLASH $F/qwen-warm-wiki-300.bin $C/qwen-engine/model-check-qa-k8.bin --vram-gb 9 --top-k 8 --still` | all 2,352 picks, 49 of 49 top tokens, `0887f49479e0968f` | the same, `0887f49479e0968f` |
| Going back to a checkpoint, with the head | `$E back $MFLASH $F/qwen-warm-wiki-300.bin $F/qwen-ref-code-tokens.bin --vram-gb 5 --still --batch 4 --tokens 8 --at 40 --head $HEAD` (1,808 experts in VRAM) | the same bits at 9 of 9 rows, `44fb1d4e934ae8fc` | the same, `44fb1d4e934ae8fc` |

The speed runs below wrote the same tokens both ways: Qwen4-35B-A3B's 600 in all four runs, and
Flash-Next's 250 never waiting, so the never-waiting mode's output does not move either.

## Speed on the reference PC

The AVX2 kernel's decode takes more instructions a block (two masks, a shift, two byte shuffles,
two moves, four widenings and four conversions, where the AVX-512 kernel takes one widening, a shift
and two float lookups), and its
multiply-adds are twice as many at half the width. One thread in the cache takes 37% longer a block.
Where RAM's rate binds (a step's one input on 8 threads or more), the two are alike; where the
threads compute more than RAM gives (6 threads; passes of several positions), AVX2 is slower. One
measurement goes the other way: 8 inputs a call in `kbench experts`, where the AVX2 path (two runs
of 4 vectors over the same rows) took 7% less than the AVX-512 kernel's one run of 8; why was not
looked into.

**`kbench kernel`** (4 GB of random IQ4_NL experts in RAM; `KEYHOLE_SIMD=avx2` for the AVX2 row; the
row is "mxfp4.rs's gemv"):

| | in the cache, one thread, ns a block of 32 weights (gate's 2,560 columns, down's 640) | from RAM, us an expert at best and the median of 3: 8 threads a core each | 12 as Windows places them | 16 | 6, a core each |
|---|---|---|---|---|---|
| AVX-512 | 1.208, 1.254 | 41.7, 41.8 | 41.6, 42.5 | 42.2, 43.6 | 42.5, 42.8 |
| AVX2 | 1.658, 1.713 | 43.3, 43.4 | 42.8, 44.1 | 42.5, 42.5 | 51.3, 53.0 |

**`kbench experts $MQ4E 8 250 N`** (the engine's own `cpu::experts_many` on 4,488 of the model's
experts in 8 GB of locked RAM, calls of 1 to 10 at random, the caller spinning 250 us between two;
the fit's us an expert, three times over):

| inputs a call | AVX-512 | AVX2 |
|---|---|---|
| 1 (a step) | 28.1, 27.8, 25.7 | 27.9, 28.7, 27.2 |
| 8 | 99.1, 100.2, 100.1 | 93.3, 94.2, 92.4 |

**The engine, Qwen4-35B-A3B's 4-bit word** (`qwen4-35b-q4`'s settings: the head in 4 bits, 16 GB of
RAM; the code prompt, 600 tokens, the most likely token), in the order AVX-512, AVX2, AVX2, AVX-512
in one rig job:

```
KEYHOLE_TIMES=1 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_BAR=0 KEYHOLE_SPARE_GB=1.2 [KEYHOLE_SIMD=avx2] \
  $E run $MQ4E $F/qwen4-35b-warm-wiki-1200.bin $F/qwen-code-prompt.bin --tokens 600 --ctx 32768 --ram-gb 16 --head $HEADQ
```

| | written, tok/s | the prompt, tok/s | the CPU's experts, ms a token | us an expert | the GPU idle until the CPU's sums, ms a token |
|---|---|---|---|---|---|
| AVX-512 | 142.25, 142.49 | 669.38, 666.71 | 0.94, 0.92 | 27.9, 27.2 | 0.70, 0.67 |
| AVX2 | 136.07, 134.02 | 649.14, 647.63 | 1.19, 1.23 | 37.8, 32.3 | 0.96, 0.98 |

Every run: 293 passes, 2.05 tokens a pass, 307 of 351 drafts kept; the drive 5.66 to 5.74 GB/s.
The passes check 2 to 4 positions, so the CPU computes up to 4 inputs an expert, where AVX2 is
furthest from AVX-512.

**The engine, Flash-Next's default mode** (never waiting, with the head; `results/now.md`'s command,
the code prompt, 250 tokens), one run each way in one rig job:

```
KEYHOLE_TIMES=1 [KEYHOLE_SIMD=avx2] $E run $MFLASH $WARMQ $F/qwen-code-prompt.bin --tokens 250 --ctx 32768 --ram-gb 24 --no-wait 0 --head $HEAD
```

| | written, tok/s | the prompt, tok/s | the CPU's experts, ms a token | us an expert | the GPU idle until the CPU's sums, ms a token |
|---|---|---|---|---|---|
| AVX-512 | 63.69 | 170.75 | 6.94 | 44.0 | 3.85 |
| AVX2 | 61.79 | 171.42 | 7.51 | 47.7 | 4.22 |

Both: 76 passes, 3.29 tokens a pass; the drive 5.25 and 5.14 GB/s.

## Tried and dropped: a decode by shifts

A decode with fewer shuffles: the block's 16 bytes in both halves of a register, one byte shuffle
placing each weight's code at byte 4m + p (the code of weight m + 8p), the nibbles masked, one
lookup of the 32 levels, then each vector of 8 out of the 32-bit lanes by two shifts and a
conversion. It gives the same bits (`kbench kernel` held them), and is slower on this processor
(`KEYHOLE_SIMD=avx2 kbench kernel`, the same build with either decode): in the cache 2.124 and 2.189
ns a block for 1.680 and 1.737; from RAM 49.1 us an expert on 8 threads for 42.7, 63.2 on 6 for
50.8. Why was not looked into; on another processor the two may rank otherwise. Taken out.

## What was not checked

- A processor without AVX-512. Its cores may run the AVX2 kernel faster or slower against their
  RAM than this one does, so the ratio above may not hold there; what holds is the bits (the unit
  test runs on any processor with AVX2).
- The plain-code path's speed (it is the old fallback, unchanged), and `KEYHOLE_SIMD=scalar` beyond the
  unit tests' scalar references.
- Taking 8 vectors at once on the AVX2 path against 4.
