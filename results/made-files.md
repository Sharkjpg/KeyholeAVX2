# The model files made on this PC: the engine's `make` against llama-quantize's files

**Status:** measured on 2026-12-06, one rig job at a time on the PC of `rig.json`. For each of its
three recipes, `keyhole-engine make` gives the bytes of the file that llama.cpp's `llama-quantize`
(build b12977) made here, header and every tensor included: each file was compared whole with
`--against`, and each was also written whole and its SHA-256 taken. The quantizers are ports of the C
code of llama.cpp's tag b12675 (the source on this PC); no block of the three files differed from
b12977's. A whole make takes 0.85 s, 33 s and 49 s.

Variables as in [README.md](README.md), and:

```
MUNC=$MAIN/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-Q8_0.gguf                      # the uncensored 8-bit file
MUNCE=$MAIN/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-Q8_0-experts-IQ4_NL.gguf      # what llama-quantize made of it
OUT=a scratch folder on the same drive as the models
```

## What `make` does

`engine/src/make.rs` says it in full. A recipe names the file it is made from and what becomes of
each tensor: `head-q4` turns the drafting head's 19 Q8_0 tensors into Q4_0 (`$HEAD4` to `$HEAD4Q`);
`experts-iq4nl` turns the 123 expert tensors of `$MQ4`'s first file into IQ4_NL (to `$MQ4E`'s first
file); `uncensored-iq4nl` turns `$MUNC`'s 120 expert tensors into IQ4_NL, 192 BF16 tensors into Q8_0
and one (`ple_conv1d`) into F16, in one pass where `docs/qwen4-35b.md` (section 10) took two steps
and a 59 GB file between them. Every other tensor is copied. Q4_0 and IQ4_NL are ported step for step
from `ggml-quants.c` (`quantize_row_q4_0_ref`; `quantize_iq4_nl` and `quantize_row_iq4_nl_impl` with
`best_index_iq4nl`, ntry 7, no importance matrix), Q8_0 and F16 from BF16 from numpy's float32
arithmetic in `lab/gguf_retype.py` (`engine/src/make/quants.rs`). The header keeps the source's
key-value pairs in their order, but for `general.quantization_version` and `general.file_type`, which
go to the end, and the split keys, which the experts' first file gets again at the end in the order
`split.no`, `split.count`, `split.tensors.count` (`engine/src/make/header.rs`).

## The gate

```
$E make head-q4 $HEAD4 $OUT/head.gguf.part              # 0.85 s
sha256sum $OUT/head.gguf.part $HEAD4Q
```

Its last line `made 32 tensors, 1069870560 bytes`; both hashes
`f4d475ad5dfb93a65c66a454fcb35ffa0fb6004278104513bdcdd9c05eb39988` with the head's release of 2026-12-07 (checked on
2026-12-08 against `llama-quantize --allow-requantize --output-tensor-type q4_0 --token-embedding-type q4_0 IN OUT
Q4_0`, b12977, which gave the same hash), and `7930a8cbf4f2f007cd7bbff9837f894d88b7b4aed0775b003d6774cfbf4ff96f`
with the release before it ([qwen4-35b.md](qwen4-35b.md), "The drafting head of 2026-12-07").

```
$E make experts-iq4nl $MQ4 --against $MQ4E              # 33.1 s
$E make uncensored-iq4nl $MUNC --against $MUNCE         # 49.5 s
```

The first: 911 lines that end `, equal`, 123 of them `q8_0 -> iq4_nl`, then `equal: the header and
tensors 1..911 of 911, 21723963232 bytes compared`. The second: 882 lines that end `, equal`, 120 of
them `q8_0 -> iq4_nl`, 192 `bf16 -> q8_0` and `[43/882] blk.1.ple_conv1d.weight bf16 -> f16, equal`,
then `equal: the header and tensors 1..882 of 882, 42971934272 bytes compared`. Each fit in one job of
180 s, so the gate needed no `--tensors`; ranges were compared too (1..40, 100..160 and 5..7), all
equal.

The two big files were then written whole into `$OUT` and hashed (Node's `crypto`, which takes 9.5 s
and 18.3 s for them):

| Recipe | Command's time | SHA-256 of the written file | Bytes |
|---|---|---|---|
| `experts-iq4nl` | 33.0 s | `216a378946c5bd49c14f0da25df02e9c0d517d7b6b2e49779d7366453b8ad145` | 21,723,963,232 |
| `uncensored-iq4nl` | 49.2 s | `2272e6c6eff61aaab005379e8b380002aa876e73b1a5b20cb8548f32aebbb602` | 42,971,934,272 |

These are the SHA-256 that `app/models/catalog.mjs` gives the two files.

## The CPU's three paths

IQ4_NL is computed with AVX-512, AVX2 or plain code, the best this CPU has (`engine/src/simd.rs`;
`KEYHOLE_SIMD=avx2` or `scalar` takes a lower one). Each path computes the 16 trial scales of a block
with the same f32 operations in the same order, so all three give the same bits:

```
                    $E make experts-iq4nl $MQ4 --against $MQ4E --tensors 1..40    # 1.675 s, again 1.668 s (AVX-512)
KEYHOLE_SIMD=avx2   $E make experts-iq4nl $MQ4 --against $MQ4E --tensors 1..40    # 1.956 s, again 1.952 s
KEYHOLE_SIMD=scalar $E make experts-iq4nl $MQ4 --against $MQ4E --tensors 1..40    # 17.7 s
```

All three print `equal: the header and tensors 1..40 of 911, 2091578464 bytes compared` (six expert
tensors, 50 million blocks). The input was in the OS's cache (the AVX-512 and AVX2 runs back to back,
twice; the plain one right after another run of the range), so the times are the CPU's. A first AVX2
run straight after the whole uncensored comparison took 2.58 s, part of its input read from the drive.
The unit test `the_vector_paths_give_the_plain_paths_bits` checks the same on 200,000 blocks of several
kinds, NaNs, infinities and subnormals among them.

## How long a make takes

| Recipe | Reads | Writes | Whole make | Whole `--against` |
|---|---|---|---|---|
| `head-q4` | 2,006,805,984 | 1,069,870,560 | 0.85 s | 1.07 s |
| `experts-iq4nl` | 38,232,743,776 (the first file) | 21,723,963,232 | 33.0 s | 33.1 s |
| `uncensored-iq4nl` | 59,402,710,592 | 42,971,934,272 | 49.2 s | 49.5 s |

The CPU sets the pace: IQ4_NL ran at about 30 million blocks a second on 16 threads, the same in the
whole `experts-iq4nl` (1.03 billion blocks in 33 s) as on tensors 100..160 (75.5 million blocks in
2.48 s); with `--threads 4` that range took 5.9 s from the cache. By the paths' times above, a make on
the AVX2 path would take about 1.2 times as long and on the plain path about 10 times as long (some
5.5 minutes for `experts-iq4nl`): an estimate from this CPU, which runs AVX-512 at half width, not a
measurement on a CPU without AVX-512. For comparison,
llama-quantize took 434 s for the uncensored file's second step on this PC (its log,
`models/Qwen4-35B-A3B-Uncensored-GGUF/quantize.log`), and the two steps about 9 minutes.

## The source's check and the errors

Before anything is written, IN must be the recipe's source: its GGUF version, its tensor count, the
type each converted tensor must have, the number of tensors each conversion takes, its split keys
(the experts' first file of two, the others one file), and a fingerprint of its tensors' names,
shapes and types in order. Otherwise make stops with a message such as `make: IN is not
Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf, which experts-iq4nl makes
Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002.gguf from: it holds 32 tensors, not 911`, exit
status 1. Thirteen wrong calls were run (`make` with no words, an unknown recipe, a missing IN, no
OUT, `--tensors` without `--against`, two ranges out of bounds, OUT in a missing folder, OUT the same
as IN, the wrong source, `--threads 0`, an unknown flag, a REF of another file): each said what was
wrong, with exit status 1, and none left an OUT behind. A make that fails part way removes OUT; a file
already at OUT loses
its name before OUT is written, so that a hard link to IN keeps IN's bytes (unit test
`a_failure_part_way_leaves_no_out`).

## Tests

`cargo test --release --offline --manifest-path engine/Cargo.toml`: 167 passed, 0 failed, 14 of them
new (`make`, `make::header`, `make::quants`): the writer, against a small GGUF written and read back
with `gguf::read`; `--against` finding a changed byte's tensor and block, and the header; the split
keys' order; Q4_0, IQ4_NL and numpy's Q8_0 on zero blocks, ties, a largest weight that is negative,
and the halves numpy rounds up where `roundf` does not; f32 to f16 against an integer rounding over
every BF16 value and 17 million f32 values.

## What was not checked

- The AVX2 and plain paths ran on this PC's CPU (AMD Zen 4) with `KEYHOLE_SIMD`, not on a CPU that
  lacks AVX-512.
- b12977's source was not read: the ports are of tag b12675, and every block of the three files came
  out equal, so the two builds round these files the same. Other files, or weights that are NaN or
  infinite, were not compared with llama.cpp's output.
- IN's key-value pairs are not part of the source's check: a source with other settings would give a
  file with another SHA-256, which the app's own check of the made file finds.
- The second file of the experts' model is not made by `make` (it holds the same bytes as `$MQ4`'s
  second file) and was not checked here.
- Memory was not measured. By design make holds at most eight buffers of 64 MiB, whatever the
  tensor's size (the uncensored file's `per_layer_token_embd` is 21.8 GB and is copied a piece at a
  time).
