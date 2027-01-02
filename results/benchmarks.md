# The benchmarks in full

Each number of [docs/benchmarks.md](../docs/benchmarks.md) with the command that made it and the record that holds it, every run that other people sent (that page has one a graphics
card, its newest), and what is known and not known of the differences between PCs. Faster reading's numbers: [reading.md](reading.md#prompts-read-in-16-bits-faster-reading-2026-12-28). Measured on the reference PC unless it is under "Other PCs". Most numbers are one run: a difference under
about 0.5 tok/s is not one. How to read the records: [README.md](README.md).

## The reference PC

| Part | What | Measured |
|---|---|---|
| GPU | AMD Radeon RX 7900 GRE, 16 GB, through Vulkan; driver Adrenalin 26.11.2, and since 2026-12-17 the one Windows names 32.0.32031.5009 (Qwen4-35B-A3B's numbers below ran on it) | a plain read 565 to 568 GB/s of its rated 576 (`results/writing.md`, "What holds today"); 15.46 to 15.86 GB of its VRAM for the engine (`docs/setup.md`). Writing UD-IQ4_XS (244.73 tok/s, 2026-12-12; `python -I lab/adlclocks.py`): the core at 2,406 to 2,595 MHz, past its rated boost of 2,245, and down to about 2,420 as it warms, held by the power limit (282 to 295 W), not heat; the memory at its top clock, 2,238 MHz; 98 to 99% busy. The driver's tuning at its defaults (`python -I lab/adltuning.py`): the memory's highest clock 2,250 MHz (up to 3,000 allowed), the core's 2,540 (up to 2,803), the power limit 0 (-10 to +15%); no number was measured with any changed |
| CPU | AMD Ryzen 7 7800X3D, 16 threads, AVX-512 | |
| RAM | 32 GB of DDR5-6000, two channels | 61 to 63 GB/s to the CPU of the 96 two channels carry; why is not known (`results/writing.md`, "The RAM's rate") |
| Drive | Fanxiang S790, 2 TB, NVMe | 6.5 GB/s on Flash-Next's file with 8 readers (`results/drafting.md`); random reads of 0.92 MB, 8 in flight, 4.06 to 4.70 GB/s (`results/writing.md`); a file reads slower as it ages ([limits.md](../docs/limits.md)) |
| PCIe | Gen4, set in the BIOS | uploads to the GPU at 19.1 GB/s, 7 times slower at the BIOS's Auto (`docs/setup.md`) |
| OS | Windows 11 | |

## The variables

`E` is the engine (`engine/target/release/keyhole-engine.exe`), `F` `engine/fixtures` (tracked), `C` `results/cache`
(the lab's inputs, not shipped) and `C4` `$C/qwen4-35b`. The model files, as `results/README.md` names them:

- `MUX`: Qwen4-35B-A3B's UD-IQ4_XS, `models/Qwen4-35B-A3B-UD-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` (the
  other UD files the same with their names); `MQ4` its 8-bit file; `HEAD4Q` its drafting head,
  `models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf`.
- `MFLASH`: Qwen3.8-Flash-Next, `models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf`
  (`ggml-org/Qwen3.8-Flash-Next-GGUF` at revision `a3e717e66206`, 102 GB); `MQ8` its 8-bit file; `HEAD` its drafting
  head, `models/Qwen3.8-Flash-Next-GGUF/mtp-Qwen3.8-Flash-Next-Q4_0.gguf`; `WARMQ` its warm-up,
  `$F/qwen-warm-wiki-1200.bin`.
- `P`: the code prompt, `$F/qwen-code-prompt.bin` (1,354 tokens). `$C4/warm-wiki-1200.bin` is the tracked
  `$F/qwen4-35b-warm-wiki-1200.bin`.
- `L`: llama.cpp's prebuilt Vulkan build for Windows, b13358, in `tools/llama.cpp/b13358-vulkan`.

## Qwen4-35B-A3B

Each file as the app starts it at a context of 32,768, in the one test of **Measure this PC** (`app/bench/tests.mjs`), the most likely token
written; the writing and most of UD-IQ4_XS's reads are the faster of two runs
([vs-llamacpp.md](vs-llamacpp.md#each-release-on-its-day), "Each release on its day", with the release before it in the same
sitting). These numbers, the README's and the app's are one file, `app/numbers.json`. At a release `app/release/measure.mjs` measures UD-IQ4_XS and
NemoChonk-Nano's IQ3_XXS; the other files keep the numbers of the release beside them. `R` is 16, 17 for UD-Q6_K_XL:

```
ENV="KEYHOLE_SPARE_GB=0.6 KEYHOLE_SAMPLING=model KEYHOLE_REJECT=1 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=32768 KEYHOLE_HEAD_SEEN=4096 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_PARK=2"
env $ENV $E run MODEL $C4/warm-wiki-1200.bin $P --tokens 3000 --ctx 32768 --ram-gb R --head $HEAD4Q --draft 8                                 # writing
env $ENV $E run MODEL $C4/warm-wiki-1200.bin $F/qwen4-35b-wiki-1200.bin --tokens 32 --ctx 32768 --ram-gb R --head $HEAD4Q --draft 8 --batch 300   # a tool's result in pieces of 300
env $ENV $E run MODEL $C4/warm-wiki-1200.bin $F/qwen-long-16k.bin --tokens 2 --ctx 32768 --ram-gb R --head $HEAD4Q --draft 8                  # the long read
```

| File | 3,000 tokens of code written, tok/s | Tokens a pass | The code prompt, 1,354 tokens | A tool's result, 1,200 tokens in pieces of 300 | The long read, 16,384 tokens | Experts in VRAM, of 10,240 | Keyhole |
|---|---:|---:|---:|---:|---:|---:|---|
| UD-IQ4_XS | **325.74** | 4.22 | 942.06 | 1,528.43 | 2,162.85 | 6,519 | 0.1.30, 2026-12-28 |
| UD-Q4_K_XL | **317.99** | 5.62 | 929.21 | 1,282.61 | 2,123.79 | 5,200 | 0.1.26, 2026-12-24 |
| UD-Q5_K_M | **272.19** | 6.73 | 808.13 | 1,345.80 | 1,993.62 | 4,736 | 0.1.26, 2026-12-24 |
| UD-Q6_K_XL | **224.88** | 5.96 | 780.66 | 1,170.04 | 2,002.93 | 4,152 | 0.1.26, 2026-12-24 |

These are without Faster reading, as the app read until release 0.1.33. **With it** ([modes.md](../docs/modes.md#faster-reading)), on by default since 0.1.34, a run each, tokens a second:

| File | The code prompt, 1,354 tokens | A tool's result, 1,200 tokens in pieces of 300 | The long read, 16,384 tokens | Keyhole |
|---|---:|---:|---:|---|
| UD-IQ4_XS | 2,011.80 | 1,597.92 | **3,064.66** | 0.1.34, 2026-12-31 |
| UD-Q5_K_M | 1,456.08 | 1,436.91 | **2,765.21** | 0.1.34, 2026-12-31 |
| NemoChonk-Nano GSQ-RCO-IQ3_XXS | 1,639.85 | 800.69 | **3,263.88** | 0.1.34, 2026-12-31 |
| Muse Glimmer GSQ-RCO-IQ3_XXS | 1,121.40 | 1,070.90 | **1,116.40** | 0.1.35, 2027-01-01 |
| Muse Glimmer GSQ-RCO-IQ2_XS | 1,122.20 | 1,070.90 | **1,114.30** | 0.1.35, 2027-01-01 |

```
node app/release/measure.mjs --reads --files qwen4-35b-iq4xs,qwen4-35b-q5km,nemochonk-gsq-iq3xxs,muse-glimmer-gsq-iq3xxs,muse-glimmer-gsq-iq2xs
```

What is written is the same with it: the test's reply comes behind a prompt read without. Qwen4-35B-A3B's pieces of 300 are read in 32 bits either way. A run waits until the load's last work is done, some 4 s in which RAM gets its last experts and the graphics card takes hold of that RAM: a chat's first message comes later than that. Beside that work,
as `run` did it up to release 0.1.33, UD-IQ4_XS read the pieces of 300 at 1,177 to 1,245 tok/s (five runs), the code prompt at 1,426 and the long one at 2,974 and 2,979; with the wait at 1,618 and 1,640, 1,992 and 3,147, for 1,592 in pieces of 300 without Faster reading in the same sitting.

Release 0.1.26 also read the tool's result in pieces of 150 (`--batch 150`) and 100,000 tokens at a context of 131,072 (`p100k.bin --tokens 2 --ctx 131072`):

| File | Pieces of 150, tok/s | 100,000 tokens, tok/s |
|---|---:|---:|
| UD-IQ4_XS | 1,215.67 | **2,276.36** |
| UD-Q4_K_XL | 1,084.89 | 2,084.03 |
| UD-Q5_K_M | 1,095.77 | 1,987.08 |
| UD-Q6_K_XL | 953.35 | 1,910.09 |
| the 4-bit-experts file | | 1,882.74 |

`p100k.bin` (the first 100,000 tokens of `docs/*.md` then `engine/src/`'s Rust files, in the order of their names, through `$E tokens $MUX @TEXT OUT`) is not tracked.

**llama.cpp b13358** on the same files on 2026-12-16, on the AMD driver before 32.0.32031.5009 (on which Keyhole 0.1.26
ran), on Vulkan at the best of its placements: 250 tokens written from
an empty context, and the code prompt read (`$L/llama-bench.exe -m $MUX -ngl 99 -ncmoe 12,14,16 -p 1354 -n 250 -r 1`;
the others in `results/vs-llamacpp.md`, "llama.cpp b13358"):

| File | Written, tok/s | Keyhole, times as fast | The code prompt, tok/s | A tool's result in pieces of 150 / 300, tok/s |
|---|---:|---:|---:|---:|
| UD-IQ4_XS | 54.98 | **5.9x** | 622.92 | 258.01 / 420.26 |
| UD-Q4_K_XL | 43.94 | **7.2x** | 530.44 | 279.52 / 442.11 |
| UD-Q5_K_M | 36.76 | **7.4x** | 381.12 | 176.37 / 297.07 |
| UD-Q6_K_XL | 34.34 | **6.5x** | 238.81 | 139.24 / 166.26 |

Its 100,000-token read on UD-IQ4_XS: 196.76 tok/s, Keyhole 0.1.26's 11.6 times as fast. Its server on UD-IQ4_XS wrote 46.12
tok/s without a draft, 34.47 with the MTP head, 38.13 with the DFlash draft. Not run: its ROCm build.

| What | Result | Command or record |
|---|---|---|
| A chat's replies, which are drawn, so that fewer drafts are kept: twenty-four of 800 tokens on UD-IQ4_XS, served with the app's settings at a context of 262,144 (0.1.25) | **204.1 tok/s**, 2.22 tokens a pass; 202.2 on 0.1.24 in the same sitting | `results/vs-llamacpp.md`, "Keyhole 0.1.25" |
| Writing in a chat of 113,000 tokens, five minutes of tool calls on UD-IQ4_XS (2026-12-22, the engine that became 0.1.25) | **301.4 and 300.1 tok/s**, 4.90 tokens a pass; 289.4 on 0.1.24 | `results/writing.md`, "A long run's commands, the moves' gaps and a draft step without its checks" |
| A chat of 125,193 tokens taken back from the drive, with **Keep long chats ready** on (0.1.25) | **0.91 s**; read again, 62.0 s | `results/long-context.md` |
| Without the drafting head, UD-IQ4_XS (release 0.1.8) | **111.82 tok/s**; with it in the same sitting 251.20, 4.22 tokens a pass | `results/archive/writing-history.md`, "Where a written pass's time goes on release 0.1.8" |
| A scripted agent session: eight requests, each adding a tool's result (0.1.8) | UD-IQ4_XS **9.2 s** (4.5 reading, 4.5 writing), UD-Q6_K_XL 15.1 s | `lab/session.py session` at temperature 0 (`results/archive/vs-llamacpp-history.md`, "Keyhole 0.1.8") |
| Sessions in the app at a context of 262,144 (old keys in RAM past 131,072) | the 4-bit-experts file 168 to 175 tok/s, UD-Q6_K_XL 127 to 130, from 132,000 to 255,000 tokens held | `results/long-context.md`, "Two sessions in the app" |
| Exactness: each file against the lab's 32-bit reference of its own weights, 46 tokens | all 1,840 picks the lab's; the 8-bit file KL −1.2e-9, the same most likely token at 46 of 46, hash `c01cb1a95f03ab1d`; the 4-bit-experts file KL 1.3e-9, `7b1ae35bde8da98a`; UD-Q4_K_M `60a33d67c58763ac`, UD-Q5_K_M `bca5f6ec7b18dfa3`, UD-IQ4_XS `ccedd55e2892fec9`, UD-Q4_K_XL `381635b3faf68f69`, UD-Q5_K_XL `5cf04e8ebdc5db2d`, UD-Q6_K_XL `0327825f23a1ce3d` | `$E verify $MQ4 $C4/warm-wiki-300.bin $C4/model-check-prose.bin --vram-gb 9 --still`; the others in `results/README.md`, "The gates" |
| How far each file is from the 8-bit file (mean KL on the code reply) | the 4-bit-experts file 1.37e-2, UD-IQ4_XS 1.77e-2, UD-Q4_K_M 1.20e-2, UD-Q4_K_XL 9.44e-3, UD-Q5_K_M 5.90e-3, UD-Q5_K_XL 4.70e-3, UD-Q6_K_XL 5.38e-3 | [quants.md](../docs/quants.md); `results/quality.md`, "How far from the 8-bit file" |
| 16-bit keys and values against 32-bit at 120,000 positions, the 4-bit-experts file | the same most likely token at 237 of 249 (95.2%), KL 8.31e-3; written at 89.47 tok/s for 80.06 | `results/long-context.md`, "16-bit keys and values at 120,000 positions" |

**Without AVX-512** the CPU's AVX2 kernels give the same bits (every gate prints the same hash). Forced on this PC
(`KEYHOLE_SIMD=avx2`), the 4-bit-experts file wrote 136.07 and 134.02 tok/s for 142.25 and 142.49, and Flash-Next 61.79
for 63.69 (`results/cards.md`).

## Other PCs

Measured on each PC by the person who runs it, with the app's **Measure this PC** ([app.md](../docs/app.md), "The Engine
screen"), and posted as an issue under the benchmark template: the code reply above with its prompt read, then a tool's
result in pieces of 300, then (since the release after 0.1.21) a long read of 16,384 tokens, the app's own settings, one
run. The reference row is the one the app compares with (`app/bench.mjs`), its prompt's read from the faster writing run
above. The rows are of the catalog's files only: Measure also takes a file of one's own, and its report says that it does
not compare. Other PCs that have run the engine: [limits.md](../docs/limits.md).

| PC | Release, file | Writing, tok/s | Tokens a pass | The code prompt, tok/s | Pieces of 300, tok/s | A long read of 16,384, tok/s | Experts in VRAM | Record |
|---|---|---:|---:|---:|---:|---:|---:|---|
| The reference PC: RX 7900 GRE 16 GB, Ryzen 7 7800X3D, 32 GB of DDR5 | 0.1.30, UD-IQ4_XS | 325.74 | 4.22 | 942.1 | 1,528.43 | 2,162.85 | 6,519 | above |
| The same PC | 0.1.24, UD-IQ4_XS | 290.96 | 4.22 | 841.3 | 1,485.01 | 2,088.07 | 6,386 | [archive/vs-llamacpp-history.md](archive/vs-llamacpp-history.md#keyhole-0124-the-releases-engine-beside-0123s-2026-12-22), "Keyhole 0.1.24" |
| The same PC | 0.1.24, UD-Q4_K_XL | 268.25 | 4.69 | 980.9 | 1,271.45 | 1,960.06 | 5,058 | the same |
| The same PC | 0.1.19, UD-IQ4_XS | 274.42 | 4.22 | 926.7 | 973.54 | 1,880.87 (below) | 6,471 | [archive/vs-llamacpp-history.md](archive/vs-llamacpp-history.md#keyhole-0119-the-releases-engine-2026-12-18), "Keyhole 0.1.19" |
| RX 9070 XT 16 GB (driver 32.0.32031.5009), Ryzen 7 9800X3D, 63 GB of RAM | 0.1.19, UD-IQ4_XS | **328.3** | 4.21 | **1,166.6** | **1,201.1** | – | 5,432 | [issue #14](https://github.com/iTroy0/Keyhole/issues/14#issuecomment-7825975093) |
| The same PC | 0.1.21, UD-IQ4_XS, the card's own tune | **336.7** | 4.21 | **1,481.7** | **1,342.8** | – | 5,830 | [issue #14](https://github.com/iTroy0/Keyhole/issues/14#issuecomment-7876504961) |
| Radeon 890M, integrated in a Ryzen AI 9 HX PRO 370, 96 GB of DDR5-5600 (32 GB of it set aside for the GPU), Linux | 0.1.18, UD-IQ4_XS | **46.8** | 4.21 | **187.1** | **110.7** | – | 10,240 | [issue #17](https://github.com/iTroy0/Keyhole/issues/17#issuecomment-7823217281) |
| RX 9070 XT 16 GB (Mesa 26.3.2), Ryzen 9 5900X, 31 GB of DDR4, Linux | 0.1.20, UD-IQ4_XS | **274.1** | 4.22 | **899.1** | **1,162.5** | – | 6,652 | [issue #24](https://github.com/iTroy0/Keyhole/issues/24) |
| Radeon 890M, integrated in a Ryzen AI 9 HX PRO 370, 62 GB of RAM (the GPU up to 42 GB of it), Linux | 0.1.22, UD-IQ2_XXS, the card's own tune | **73.1** | 4.87 | **281.9** | **254.4** | **262.4** | 10,240 | [issue #17](https://github.com/iTroy0/Keyhole/issues/17#issuecomment-7915450344) |
| Radeon 890M, integrated in a Ryzen AI 9 HX PRO 370, one 48 GB module of RAM (16 GB of it set aside for the GPU), Linux | 0.1.22, UD-IQ2_XXS, the card's own tune | **40.8** | 4.87 | **205.2** | **194.7** | **178.7** | 10,240 | [issue #28](https://github.com/iTroy0/Keyhole/issues/28) |
| Radeon 780M, integrated in a Ryzen 7 8745H (driver 32.0.32031.5009), 48 GB of RAM (the GPU up to 30 GB of it), Windows 11 | 0.1.34, UD-IQ4_XS, the card's own tune, read with Faster reading | **53.4** | 4.21 | **376.1** | **229.6** | **326.4** | 10,240 | [issue #118](https://github.com/iTroy0/Keyhole/issues/118) |
| RX 7900 XTX 24 GB (driver 32.0.32031.5009), Ryzen 9 7950X, 64 GB of RAM | 0.1.24, UD-Q4_K_XL | **352.1** | 4.74 | **902.4** | **1,582.2** | **2,474.1** | 8,663 | [issue #29](https://github.com/iTroy0/Keyhole/issues/29) |
| The same PC | 0.1.24, UD-IQ4_XS | **389.7** | 4.38 | **2,799.6** | **1,868.1** | **2,769.8** | 10,240 | [issue #29](https://github.com/iTroy0/Keyhole/issues/29#issuecomment-8003180165) |
| The same PC | 0.1.27, UD-IQ4_XS | **418.8** | 4.38 | **2,988.7** | **1,962.1** | **2,989.1** | 10,240 | [issue #29](https://github.com/iTroy0/Keyhole/issues/29#issuecomment-8074948712) |
| RX 9070 XT 16 GB (driver 32.0.32031.5009), Core Ultra 7 265K, 47 GB of RAM | 0.1.25, UD-IQ4_XS | **322.4** | 4.14 | **1,678.1** | **1,609.9** | **2,536.8** | 5,948 | [issue #30](https://github.com/iTroy0/Keyhole/issues/30#issuecomment-8009440901) |
| The same PC | 0.1.25, UD-IQ4_XS, `KEYHOLE_MMA_FLOATS=1` and `KEYHOLE_TURN=1` | **324.6** | 4.18 | **1,726.2** | **1,645.4** | **2,654.9** | 5,887 | the same |
| The same PC | 0.1.26, UD-IQ4_XS | **335.6** | 4.16 | **1,231.7** | **1,177.7** | **2,571.1** | 5,744 | [issue #30](https://github.com/iTroy0/Keyhole/issues/30#issuecomment-8043755729) |
| RX 9070 XT 16 GB (driver 32.0.32031.5009), Ryzen 7 9800X3D, 31 GB of RAM | 0.1.27, UD-IQ4_XS | **359.0** | 4.37 | **1,507.5** | **1,655.2** | **2,703.8** | 5,957 | [issue #39](https://github.com/iTroy0/Keyhole/issues/39) |
| RX 7800 XT 16 GB (driver 32.0.32031.5009; undervolted, its power limit 10% lower), a "Genuine Intel(R) CPU 0000 @ 2.60GHz" of 16 threads, 32 GB of RAM | 0.1.28, UD-Q5_K_M, the defaults, which the card's own tune kept | **143.0** | 6.68 | **310.4** | **1,017.5** | **1,431.0** | 4,482 | [issue #44](https://github.com/iTroy0/Keyhole/issues/44) |
| The same PC | 0.1.29, UD-IQ4_XS | **246.3** | 4.22 | **457.7** | **474.2** | **503.4** | 5,951 | [issue #49](https://github.com/iTroy0/Keyhole/issues/49) |
| The same PC, its DDR4 at 2,133 MT/s | 0.1.30, UD-IQ4_XS, the card's own tune | **257.4** | 4.21 | **415.9** | **1,152.4** | **1,648.2** | 6,369 | [issue #53](https://github.com/iTroy0/Keyhole/issues/53) |
| The same PC, its DDR4 at 3,200 MT/s | the same | **269.9** | 4.22 | **401.9** | **1,178.8** | **1,692.2** | 6,323 | [issue #54](https://github.com/iTroy0/Keyhole/issues/54) |
| The same PC | 0.1.30, Q8_0 with experts in IQ4_NL, which the tune does not cover | **303.2** | 6.65 | **383.5** | **589.7** | **1,405.7** | 5,740 | [issue #55](https://github.com/iTroy0/Keyhole/issues/55) |
| RX 7800 XT 16 GB (driver 32.0.32031.5009), Ryzen 7 9800X3D, 32 GB of RAM, its drive at 0.91 GB/s | 0.1.33, UD-IQ4_XS, the defaults, which the card's own tune found best | **285.0** | 4.22 | **349.3** | **1,142.8** | **1,460.1** | 6,114 | [issue #87](https://github.com/iTroy0/Keyhole/issues/87) |
| RX 9070 16 GB (driver 32.0.32031.5009), Ryzen 7 9700X, 31 GB of RAM | 0.1.31, UD-Q3_K_XL, the defaults, which the card's own tune found best | **350.7** | 5.37 | **1,294.7** | **1,236.5** | **2,218.3** | 6,396 | [issue #58](https://github.com/iTroy0/Keyhole/issues/58#issuecomment-8172602465) |
| The same PC | 0.1.32, UD-IQ4_XS | **347.0** | 4.21 | **1,408.8** | **1,466.4** | **2,273.2** | 6,397 | [issue #65](https://github.com/iTroy0/Keyhole/issues/65) |
| RX 9070 XT 16 GB (driver 32.0.32031.5009), Ryzen 7 9800X3D, 31 GB of RAM, its drive at 1.15 GB/s | 0.1.32, UD-IQ4_XS, the defaults, which the card's own tune found best | **337.5** | 4.21 | **303.4** | **1,547.3** | **1,733.9** | 6,129 | [issue #72](https://github.com/iTroy0/Keyhole/issues/72) |
| The same PC, once more | the same | **337.1** | 4.21 | **304.2** | **1,538.7** | **1,730.4** | 6,124 | [issue #73](https://github.com/iTroy0/Keyhole/issues/73) |
| RX 6900 XT 16 GB (driver 32.0.21045.29003), Ryzen 5 5600, 16 GB of RAM | 0.1.36, UD-IQ4_XS, its own tune (writing +5.2%, reading +6.1% of the GPU's time) | **164.7** | 4.38 | **728.9** | **860.4** | **965.6** | 5,943 | [issue #143](https://github.com/iTroy0/Keyhole/issues/143), [the tune](https://github.com/iTroy0/Keyhole/issues/147) |
| RX 6800 16 GB (driver 32.0.21045.29003), Ryzen 7 5800X, 32 GB of RAM | 0.1.32, UD-IQ4_XS | **136.9** | 4.38 | **605.5** | **637.1** | **657.5** | 6,308 | [issue #74](https://github.com/iTroy0/Keyhole/issues/74) |
| The same PC | the same, the card's own tune | **155.1** | 4.37 | **676.6** | **693.6** | **724.1** | 6,515 | [issue #75](https://github.com/iTroy0/Keyhole/issues/75) |
| RX 6950 XT 16 GB (driver 32.0.21045.35002), Ryzen 7 5700X, 32 GB of RAM | 0.1.29, UD-IQ4_XS | **155.2** | 4.37 | **573.4** | **765.9** | **859.8** | 6,184 | [issue #45](https://github.com/iTroy0/Keyhole/issues/45) |
| The same PC | 0.1.30, UD-IQ4_XS, the card's own tune | **181.1** | 4.38 | **756.7** | **853.2** | **928.4** | 6,338 | [issue #45](https://github.com/iTroy0/Keyhole/issues/45#issuecomment-8145701547) |
| Radeon Vega Frontier Edition 16 GB (driver 31.0.21927.6001), Core i5-9600K, 16 GB of RAM, Windows 10 | 0.1.32, UD-IQ4_XS, the card's own tune | **85.6** | 4.38 | – | **335** | **380** | – | [issue #56](https://github.com/iTroy0/Keyhole/issues/56#issuecomment-8181797590) |
| Radeon 740M, integrated in a Ryzen 5 220, 31 GB of RAM (the GPU up to 10 GB of it; driver 32.0.21032.4002) | 0.1.26, UD-Q2_K_XL, the card's own tune | **18.5** | 8.72 | **78.3** | **45.3** | **65.1** | 4,939 | [issue #37](https://github.com/iTroy0/Keyhole/issues/37) |
| RX 7900 GRE 16 GB (driver 32.0.32029.2010), Ryzen 7 5700X3D, 32 GB of RAM, Windows 10 | 0.1.35, UD-IQ4_XS, the family's built-in shapes, read with Faster reading | **282.9** | 4.38 | **1,803.0** | **1,326.6** | **2,646.7** | 6,513 | [issue #124](https://github.com/iTroy0/Keyhole/issues/124) |
| Radeon AI PRO R9700 32 GB at a power limit of 210 W for its 300 (driver 32.0.32031.5009), Ryzen 7 9700X, 62 GB of RAM | 0.1.36, UD-IQ4_XS, the defaults, which the card's own tune found best, read with Faster reading; the first of two runs | **375.3** | 4.21 | **3,606.9** | **1,539.9** | **3,504.2** | 10,240 | [issue #134](https://github.com/iTroy0/Keyhole/issues/134) |
| The same PC | 0.1.36, UD-IQ4_XS, the same, in exact mode; the second of four runs | **376.2** | 4.21 | **2,404.6** | **1,542.1** | **2,350.8** | 10,240 | [issue #134](https://github.com/iTroy0/Keyhole/issues/134) |
| RX 9070 XT 16 GB (driver 32.0.32031.5009), Ryzen 7 7800X3D, 31 GB of RAM | 0.1.36, UD-IQ4_XS, the defaults, which the card's own tune found best, read with Faster reading | **379.7** | 4.21 | **2,278.2** | **1,800.4** | **4,062.9** | 6,086 | [issue #136](https://github.com/iTroy0/Keyhole/issues/136) |
| RX 9070 16 GB (driver 32.0.32031.5009), Ryzen 7 9700X, 31 GB of RAM, 15 GB of VRAM asked for (`--vram-gb`), its drive at 3.32 GB/s | 0.1.36, UD-Q3_K_XL (Dynamic v3.5), read with Faster reading | **393.3** | 5.89 | **1,590.9** | **1,069.4** | **3,368.9** | 6,505 | [issue #139](https://github.com/iTroy0/Keyhole/issues/139) |

The long read is the first 16,384 tokens of the README's long prompt (`engine/fixtures/qwen-long-16k.bin`: `p100k.bin`'s
first 16,384, [archive/cards-history.md](archive/cards-history.md#the-engine-on-an-nvidia-card-an-rtx-4070-with-a-ryzen-7-9800x3d) says how that is made), read in the engine's own pieces of up to
2,048 as the app reads a long prompt, at the context of 32,768. The reference PC's, which the app compares with, are in the table of
[Qwen4-35B-A3B](#qwen4-35b-a3b), with 6,284, 5,051, 4,591 and 4,021 experts in VRAM at that load, file by file. In 0.1.19's row it is the engine's of 2026-12-20, after release 0.1.21, with 5,859 experts in VRAM. The code
prompt is read right after a load, when half of its time is a wait for the drive: it moves by up to a fifth from run to
run on one engine.

Each PC ran the release its row names. Against the reference PC on 0.1.19 too, and with nearly the same tokens a
pass (4.21 for 4.22), the RX 9070 XT's passes took about 17% less time; it read the code prompt 26% faster and the pieces of 300 23% faster, with 1,039 fewer experts in VRAM. With 0.1.16 (driver
32.0.32029.2010) the same PC wrote 309.3 tokens a second and read 1,312.0 and 1,026.9 with 5,795 experts in VRAM ([issue #14](https://github.com/iTroy0/Keyhole/issues/14)): 0.1.19 wrote 6.1% faster and read the
pieces of 300 17% faster with 363 fewer experts in VRAM, while the code prompt's read was 11% slower. That drop is not
explained: fewer experts in VRAM (other programs were open during the run), the newer driver and read kernels chosen on
an RDNA3 card are each possible, none measured. Where the 17% comes from is not measured either: by the makers'
ratings it moves 640 GB/s to the RX 7900 GRE's 576 at a higher clock, and the Ryzen 7 9800X3D (Zen 5) runs AVX-512 at
full width where the 7800X3D (Zen 4) takes it in two halves.

With 0.1.21 and the card's own tune (2026-12-19: reading +2.9% of the GPU's time kept, writing left at the defaults; the
matrix units on), the same PC wrote 2.6% faster than with 0.1.19, read the code prompt 27.0% faster and the pieces of 300
11.8% faster, with 398 more experts in VRAM. On the reference PC the release's prompt kernels gave 11.8% and 4.5% on those
two reads, without a tune ([reading.md](reading.md#the-four-sections-of-2026-12-19-together), "The four sections of 2026-12-19 together").
How much of the RX 9070 XT's gain is the kernels', the tune's and the extra experts' is not measured apart.

The RX 6950 XT is the first RDNA2 card in the table. With nearly the reference PC's tokens a pass and experts in VRAM it takes about twice its time everywhere: most of that is the chip's arithmetic
([cards.md](cards.md#an-rx-6950-xt-rdna2-half-the-arithmetic-and-one-kernel-out-of-registers-2026-12-27)). The RX 7800 XT's report blames its processor: the CPU computes the 12.3% of the experts' picks
that RAM serves, in 53% of a written token's time, where the reference PC writes the same file 1.9 times as fast.

On 0.1.30 with its own tune (writing +9.8%, reading +8.7% of the GPU's time) the RX 6950 XT writes 17% faster than on 0.1.29 and reads the code prompt 32%, the pieces of 300 11% and the 16,384 tokens 8% faster. What the release and what the tune gave is not measured apart. An RX 6800's tune kept +5.3% and +11.7%
([issue #51](https://github.com/iTroy0/Keyhole/issues/51), a file of its owner's), with eleven of the same shapes.
The RX 7800 XT read the pieces of 300 and the 16,384 tokens at 474 and 503 tok/s on 0.1.29 and at 1,152 and 1,648 on 0.1.30; what held it back then is not known. With its DDR4 at 3,200 MT/s for 2,133 it writes 5% faster: the CPU's experts take 0.7 ms of a token for 0.9. Its drive gave the loads 1.7 to 1.9 GB/s, and the code
prompt, half of which waits for the drive on the reference PC, stays at some 400 tok/s. With the experts in IQ4_NL the CPU takes as long a token as with IQ4_XS, and the 303 tok/s come of the drafts: 6.65 tokens a pass for 4.22, on another text.

The RX 7900 XTX is the first card of 24 GB in the table, and UD-IQ4_XS on it is the fastest row. All 10,240 of that file's
experts fit its VRAM, so a token waits for neither the CPU nor the drive: against the reference PC on the same release and
file it wrote 34% faster with nearly the same tokens a pass (4.38 for 4.22), so its passes took 23% less time, read the pieces
of 300 26% and the 16,384 tokens 33% faster, and the code prompt, half of whose read the reference PC waits for the drive
(above), 3.3 times as fast. UD-Q4_K_XL does not fit whole: with 8,663 of its experts in VRAM for the reference PC's 5,058,
99.0% of a written token's picks from there, it wrote 31% faster, its passes also in 23% less time, and read the pieces of 300
24% and the 16,384 tokens 26% faster. There the code prompt was read 8% slower: that read waits for the drive, which gave this
load 2.88 GB/s; how much of the difference is the drive's is not measured. Both reports name the GPU itself as the limit; by
the makers' ratings it moves 960 GB/s to the RX 7900 GRE's 576. On 0.1.27 the same PC wrote UD-IQ4_XS 7.5% faster than on 0.1.24 and read 5.0 to 7.9% faster.

The RX 9070 XT beside a Core Ultra 7 265K is the table's first Intel processor. Against the reference PC on the same release and
file it wrote 9% faster, read the code prompt 90%, the 16,384 tokens 25% and the pieces of 300 5% faster, with 606 fewer
experts in VRAM; a tune found the engine's defaults best there ([issue #30](https://github.com/iTroy0/Keyhole/issues/30)).
Its second row has the two switches that read a long prompt as an RX 7600 to 7900 does by itself, which work on this card
since 0.1.25 and are its default in the release after it. Two runs each way, in the order without, with, with, without (the
rows are the second of each; [the first](https://github.com/iTroy0/Keyhole/issues/30#issuecomment-8006807144) had some 400 fewer experts in VRAM):
the 16,384 tokens were read 3.6 and 4.7% faster, the pieces of 300 2.5 and 2.2%, the code prompt 1.8 and 2.9%, and the reply was
written as fast (317.0 for 318.6 and 324.6 for 322.4), with 61 to 78 fewer experts in VRAM. Its third row is release 0.1.26,
where that way is this card's default, with no switch set: one run, the reply written 3 to 6% faster than in the four runs of 0.1.25, the
16,384 tokens read as fast as in them (2,444 to 2,655), and the pieces of 300 slower than in any (1,378.6 to 1,645.4). Why is not known.
On the reference PC the two releases read those pieces within 1.1% of each other (1,510.9 for 1,527.6).

The row of 0.1.27 beside a Ryzen 7 9800X3D is the fastest of an RX 9070 XT in the table for writing, the pieces of 300 and the 16,384 tokens. With no setting
changed, and with a tune that found the engine's defaults best, it wrote 16% faster than the reference PC did on 0.1.26, read the 16,384 tokens 30% and the pieces
of 300 10% faster, with 620 fewer experts in VRAM; the drive served 0.1% of the picks. So the slower pieces of 300 of the row before it are not this card's rule.

The RX 6800 waits for its graphics card: 88% of a written token's time. Its own tune saves 14.1% of the GPU's time in writing and 8.1% in reading. With it the card writes 13% faster and reads the 16,384 tokens 10% faster, with 207 more experts in VRAM ([issue #75](https://github.com/iTroy0/Keyhole/issues/75)).

Another RX 7900 GRE, with driver 26.11.2, found two shapes that read 9.0% faster (noise 2.3%) in its tune of UD-IQ4_XS with 0.1.32: `q5k@2048=8x4x8g128/apart/from16` and `gate=16x1x512/w8/alt8` ([issue #78](https://github.com/iTroy0/Keyhole/issues/78)). On the reference PC, the same card with driver 26.12.1, the tune of 0.1.33 finds the engine's defaults best: 0.0% in writing and in reading, noise 0.2% and 0.1% (`$E tune MODEL --head HEAD --ctx 131072 --ram-gb 14`). So the built-in shapes stay. With driver 26.12.1 and release 0.1.33 that card's own tune finds them best too.

The RX 9070 XT's two runs of 0.1.32 wait for the drive, which gave 1.15 GB/s at the load and 4.95 in its run of 0.1.27: a test begins with a fresh engine, and what neither VRAM nor RAM holds then comes from the drive in the first prompts. In a chat that has gone on for a while nothing does.
The RX 7800 XT beside a Ryzen 7 9800X3D waits for its drive too, which gave 0.91 GB/s: its reads say little about the card. It writes 6% faster than the other RX 7800 XT did on 0.1.30, 285.0 tokens a second for 269.9.

The Vega Frontier Edition is the first card from before the RX 5000 in the table. Without its drafting head it wrote 42.2 tokens a second. Its tune saves 6.3% of the GPU's time in writing and 39.1% in reading
([issue #62](https://github.com/iTroy0/Keyhole/issues/62)).

**With Faster reading** ([modes.md](../docs/modes.md#faster-reading)) on two RX 9000 cards and an RX 7800 XT, release 0.1.32 under Windows 11, no setting changed besides:

| PC | File | Writing, tok/s | Tokens a pass | The code prompt, tok/s | Pieces of 300, tok/s | A long read of 16,384, tok/s | Experts in VRAM | Record |
|---|---|---:|---:|---:|---:|---:|---:|---|
| RX 9070 XT 16 GB, Ryzen 7 9800X3D, 31 GB of RAM | UD-IQ4_XS | 553.0 | 7.96 | **2,624.2** | **1,744.5** | **3,793.6** | 6,158 | [issue #63](https://github.com/iTroy0/Keyhole/issues/63) |
| RX 9070 16 GB, Ryzen 7 9700X, 31 GB of RAM | UD-IQ4_XS | 365.7 | 4.36 | **2,216.1** | **1,487.0** | **3,307.8** | 6,335 | [issue #65](https://github.com/iTroy0/Keyhole/issues/65) |
| The same PC | UD-Q3_K_XL | 400.0 | 6.71 | **2,191.8** | **1,238.4** | **3,241.4** | 6,342 | [issue #58](https://github.com/iTroy0/Keyhole/issues/58#issuecomment-8181686186) |
| RX 7800 XT 16 GB, a "Genuine Intel(R) CPU 0000 @ 2.60GHz" of 16 threads, 32 GB of RAM | UD-IQ4_XS, the card's own tune | 431.4 | 8.52 | **1,146.4** | **1,265.6** | **2,325.0** | 6,360 | [issue #67](https://github.com/iTroy0/Keyhole/issues/67) |
| The same PC | UD-Q5_K_M | 152.0 | 3.82 | **858.5** | **1,106.3** | **1,752.4** | 4,479 | [issue #68](https://github.com/iTroy0/Keyhole/issues/68) |
| The same PC | Q8_0 with experts in IQ4_NL | 230.1 | 4.35 | **946.3** | **604.3** | **2,118.2** | 5,755 | [issue #69](https://github.com/iTroy0/Keyhole/issues/69) |

Against its own rows above without the switch, the RX 9070 read the 16,384 tokens 46% faster with either file and the code prompt 57 and 69% faster. Pieces of 300 are read exactly with it too, and went as fast as before. The RX 9070 XT was measured without it on the same release only once its drive gave 1.15 GB/s for the 5.89 of this run, so the two do not compare; on 0.1.27, with the drive at 4.95, it read the 16,384 tokens at 2,703.8. In use its owner saw some
3,300 tokens a second read at half of a context of 262,144, and 270 (thinking) to 400 (code) written, 220 at that length.

The RX 7800 XT read the 16,384 tokens 37% faster than its exact run of 0.1.30 had with UD-IQ4_XS (1,692.2), 51% with the experts in IQ4_NL (1,405.7) and 22% faster than on 0.1.28 with UD-Q5_K_M (1,431.0). No exact run of the same release is there yet.

**The writing of these six rows is not a speed to compare.** What a model writes is computed as in exact mode with the switch on. But behind a prompt read in 16 bits it is another text, and the test has it go on from a file of code with the likeliest token every time, for 3,000 tokens, which is past that file's end. Where what comes there repeats
itself, nearly every draft is kept. The test's writing run on the reference PC, release 0.1.32's engine, UD-IQ4_XS, at four amounts of VRAM:

| | Experts in VRAM | Writing, tok/s | Tokens a pass | Lines that the reply had written before |
|---|---:|---:|---:|---:|
| exact | 6,583 | 325.4 | 4.22 | 20 of 259 |
| Faster reading | 6,539 | 410.7 | 6.42 | 126 of 236 |
| Faster reading, `--vram-gb 10.4` | 6,103 | 495.6 | 8.57 | 101 of 148 |
| Faster reading, `--vram-gb 10` | 5,868 | 328.2 | 4.42 | 54 of 291 |
| Faster reading, `--vram-gb 9.6` | 5,634 | 446.5 | 7.63 | 108 of 158 |

```
KEYHOLE_READ16=1 $E run $MUX $F/qwen4-35b-warm-wiki-1200.bin $F/qwen-code-prompt.bin --tokens 3000 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8     # with the variables the app sets (app/engine/modes.mjs)
```

Since the release after 0.1.32 the test writes its reply behind the prompt read exactly, with the switch on too, and reads the prompt with it in a run of its own.

The Radeon 890M has no memory of its own: it holds all 10,240 experts, but in the PC's RAM, which moves at most 89.6 GB/s by its
rating to the RX 7900 GRE's 576. So its passes take 5.8 times as long (on 0.1.18, without 0.1.19's kernel shapes for AMD's cards). Before 32 GB were set aside for it in the BIOS and the
processor's cores were set to Linux's `performance` governor, the same PC wrote 34.2 tokens a second and read 174.4 and 101.6
([issue #17](https://github.com/iTroy0/Keyhole/issues/17#issuecomment-7818575888)).

The Radeon 740M is the smallest GPU in the table: by AMD's specifications 4 compute units, where the 890M has 16 and the RX 7900 GRE 80.
It wrote a pass in some 470 ms, and the GPU's work took 90% of a written token's time. Its tokens a pass do not compare with the other rows': 8.72 is more than the 8 that a pass of the
drafting head's own drafts writes at most, so part of that reply was copied out of its own context. With a file of its owner's the same PC
wrote 5.5 tokens a second without a drafting head and 15.1 with one ([issue #36](https://github.com/iTroy0/Keyhole/issues/36), whose text now has the second run).

On Linux, an RX 9070 XT beside a Ryzen 9 5900X (Zen 3, DDR4-3200, PCIe 3.0) wrote as fast as the reference PC on 0.1.19
(274.1 tokens a second for 274.42), read the code prompt 3% slower and the pieces of 300 19% faster, with 181 more experts in VRAM. On
that PC two exact switches wrote 3.1% more together, `KEYHOLE_POOL_PIN=1` and `KEYHOLE_MADE_RUNS=8` (271.8 for 263.6 on
0.1.19's engine), and a drafting head of the release before 2026-12-07 cost a fifth of the writing (2.62 tokens a pass
for 4.21; [issue #24](https://github.com/iTroy0/Keyhole/issues/24)).

## Qwen3.8-Flash-Next

Release 0.1.15's engine (2026-12-16) as the app starts the file, the code prompt and a reply of 3,000 tokens with the
head ([archive/vs-llamacpp-history.md](archive/vs-llamacpp-history.md#keyhole-0115-the-releases-engine-2026-12-16), "Keyhole 0.1.15"). Its best, 0.1.3's of 2026-12-08, ran hours
after the file was written anew, when the drive read it at 6.21 GB/s ("Keyhole 0.1.3"):

```
env KEYHOLE_SPARE_GB=0.6 KEYHOLE_MMA=0 $E run $MFLASH $WARMQ $P --tokens 3000 --ctx 32768 --ram-gb 24 [--no-wait 0] --head $HEAD
```

| What | Result | Command or record |
|---|---|---|
| Writing, never waiting (`qwen`, the default) | **52.25 tok/s**; 61.47 on 0.1.3 | above, with `--no-wait 0` |
| Writing, exact (`qwen-exact`) | **29.58 tok/s**; 36.00 on 0.1.3 | above |
| Reading the code prompt | **196.03 tok/s** never waiting, 197.83 exact; 213.25 on 0.1.3 | above |
| Claude Code sessions, never waiting, with the head (2026-12-04) | **53.8 tok/s** over 26 requests and 58,032 tokens; 42.0 without the head | the server's log, summed ("How to repeat one"; `results/clients.md`) |
| The 8-bit file, exact (`qwen-q8`), 250 tokens | **11.3 tok/s**; the 4-bit file the same way, 21.6 | `KEYHOLE_TIMES=1 $E run $MQ8 $WARMQ $P --ctx 32768 --ram-gb 24 --follow KEPT.bin` (`results/files.md`) |
| llama.cpp b13358 on the same file | **5.36 tok/s** written (every expert on the CPU), the prompt read at 17.58: Keyhole writes 9.7 times as fast never waiting, 5.5 times exact, and reads 11 times as fast | `$L/llama-bench.exe -m $MFLASH -ngl 99 -ncmoe 48 -p 0 -n 64 -r 1 --no-warmup` (`results/vs-llamacpp.md`) |
| Exactness: 46 tokens against the lab's 32-bit reference | all 2,208 expert picks the same, KL 1.3e-9, hash `f6619eb5c28cdb77` | `$E verify $MFLASH $F/qwen-warm-wiki-300.bin $C/model-check-qwen.bin --vram-gb 9 --still` ([CONTRIBUTING.md](../CONTRIBUTING.md) says how the check file is made) |
| Against llama.cpp on the same tokens | KL 8.42e-4 (its CPU backend) and 7.09e-4 (Vulkan), its two backends 5.42e-4 apart; the same most likely token at 46 of 46 | `$E against $MFLASH $WARMQ $F/qwen-ref-prose-tokens.bin PROSE-LLAMA-CPU.gguf PROSE-LLAMA-GPU.gguf` (`results/archive/exactness-history.md`, "Stage 1") |

Never waiting stands in for the experts neither VRAM nor RAM holds: 5.2% of a session's picks without the head, 5.9 to
6.7% with it; the mean KL from exact on the code reply is 1.58e-2 without the head, 1.63e-2 with it
([archive/now-to-0.1.25.md](archive/now-to-0.1.25.md), "How far from exact"). What each mode promises: [modes.md](../docs/modes.md).

## NemoChonk-Nano-95B-A7B

Exact, the only mode of this model, with its drafting head, at a context of 131,072 (the app's own choice) with 21 GB of RAM for experts and 0.6 GB of the GPU's memory left free.
How the model is computed and checked, and what its files are: [nemochonk.md](../docs/nemochonk.md).

**Ordinary requests**, through the server: a class to write, a question in prose, a page to write with a tool, a sum to think about, and two files of 6,107 tokens to review; 420 tokens
each, drawn at temperature 1.

| File | Written, tok/s over all five | By request | Tokens a pass | The two files read, tok/s | Experts in VRAM, and room for in RAM |
|---|---:|---:|---:|---:|---:|
| IQ3_XXS | **146.9** | 128.2 to 166.6 | 1.78 | 1,325 | 4,865 and 9,018 |
| IQ2_XXS | **171.3** | 153.8 to 192.4 | 1.78 | 1,360 | 6,721 and 11,978 |
| IQ2_XS | **164.1** | 147.5 to 175.6 | 1.84 | 1,378 | 5,947 and 10,770 |
| IQ2_S | **156.0** | 139.1 to 170.6 | 1.82 | 1,315 | 5,345 and 9,823 |
| IQ3_S | **127.2** | 108.0 to 142.0 | 1.85 | 1,329 | 4,331 and 8,327 |
| UD-Q4_K_XL | **63.0** | 55.3 to 72.4 | 1.82 | 1,092 | 2,801 and 6,267 |

On 0.1.29 IQ3_XXS writes 153 over the same five.

The model has 14,336 experts and the drafting head 512. VRAM and RAM hold 94 of 100 of them in IQ3_XXS, 85 in IQ3_S, all in the three files of 2 bits and 61 of 100 in UD-Q4_K_XL, whose others are read from the drive as a
token picks them: that is what makes it slower.

**The further files of the app's list**, over the same five requests at the same settings, on the engine of 2 January 2027 (0.1.36 and what follows it), in one sitting whose first and last file was IQ3_XXS of the table above, at 147.3 and 147.8 tokens a second:

| File | Written, tok/s over all five | By request | Tokens a pass | The two files read, tok/s | Experts in VRAM, and room for in RAM |
|---|---:|---:|---:|---:|---:|
| unsloth's UD-Q3_K_XL, 49.9 GB | **77.3** | 70.0 to 85.2 | 1.79 | 1,335 | 3,173 and 6,589 |
| unsloth's UD-IQ3_XXS, 41.4 GB | **96.9** | 88.6 to 103.8 | 1.79 | 1,384 | 3,796 and 7,979 |
| unsloth's UD-Q2_K_XL, 38.3 GB | **112.3** | 90.7 to 129.7 | 1.89 | 1,377 | 4,221 and 8,629 |
| unsloth's UD-IQ2_XXS, 26.8 GB | **151.1** | 124.6 to 183.3 | 1.78 | 1,498 | 6,344 and 12,404 |
| Abiray's Uncensored GSQ-RCO-IQ3_XXS, 37.2 GB | **145.9** | 129.2 to 159.1 | 1.83 | 1,612 | 4,725 and 9,018 |
| Abiray's Uncensored GSQ-RCO-IQ2_S, 34.3 GB | **158.4** | 140.8 to 175.9 | 1.79 | 1,602 | 5,228 and 9,823 |
| Kujirachan's UD-IQ2_XXS, 26.8 GB | **159.3** | 143.0 to 177.6 | 1.77 | 1,496 | 6,344 and 12,404 |

The first three do not fit 32 GB of RAM beside a card of 16 GB: 34, 21 and 13 of 100 experts, the drafting head's among them, lie on the drive, and a token that picks one waits for it. UD-IQ3_XXS gave 72.2 at its place in that sitting, where something else on the PC took the processor (the experts there took 6.5 to 8.9 ms a token); it was run twice more right after, at 96.9 and 94.6, and the table has the first of these.
UD-Q2_K_XL and UD-IQ3_XXS, which have packings that no listed file had, were held against references made from the files themselves, in runs of 1, 4 and 46 tokens: all 1,288 picks and the likeliest token at 46 of 46 positions the same, a KL of 1.9e-12 and 2.5e-12 on average, and one hash each.
Kujirachan's UD-Q4_K_XL, 53 GB in the packings of unsloth's, has not been run here.

A processor without AVX-512 takes longer for the experts in RAM, with the same text: over the class, the page and the review IQ3_XXS writes 131 tokens a second for 148 where the same Ryzen 7 7800X3D is held to AVX2
(`KEYHOLE_SIMD=avx2`).

**The one test of both models**, **Measure this PC** ([app.md](../docs/app.md), "The Engine screen"), at a context of 32,768 with 21 GB of RAM for experts: a prompt of 1,354 tokens with a file of code
and 3,000 tokens of a Python program written behind it, drawn at temperature 1 with one seed, a tool's result of 1,200 tokens in pieces of 300, and a long read of 16,384 tokens; tokens a second. The writing is the faster of two runs.

| File | 3,000 tokens of code written, tok/s | Tokens a pass | The code prompt, 1,354 tokens | A tool's result, 1,200 tokens in pieces of 300 | The long read, 16,384 tokens | Experts in VRAM, of 14,336 | Keyhole |
|---|---:|---:|---:|---:|---:|---:|---|
| NemoChonk-Nano's GSQ-RCO-IQ3_XXS | **182.63** | 2.28 | 1,383.56 | 766.87 | 1,647.82 | 4,864 | 0.1.29, 2026-12-28 |

```
node app/bench.mjs nemochonk-gsq-iq3xxs
```

Up to release 0.1.29 the app's test of this model was another: 1,500 tokens of an answer to a question about the same code, a prompt of 1,317 tokens, an article of 1,197 and a long read of 15,822. On 0.1.28 it gave, in
the order of the columns above, IQ3_XXS 149.2, 1.95, 1,039, 553, 1,369 and 4,858 experts, IQ2_XXS 198.3, 2.29, 1,247, 881, 1,383 and 6,731, and UD-Q4_K_XL 70.7, 2.06, 376, 138, 1,369 and 2,802. With 3,000 tokens
two of the six files were done with that answer before the end and a third began it anew, so the question asks for a larger program now: none of the six is done with it in 3,000 tokens.

**Other PCs**, sent by the people who run them. The rows of 0.1.30 and later are of the one test above; the others are of the app's test up to 0.1.29, which does not compare with it:

| PC | Release, file | Writing, tok/s | Tokens a pass | The code prompt, tok/s | Pieces of 300, tok/s | The long read, tok/s | Experts in VRAM | Record |
|---|---|---:|---:|---:|---:|---:|---:|---|
| RX 9070 16 GB (driver 32.0.32031.5009), Ryzen 7 9700X, 31 GB of RAM | 0.1.30, IQ3_XXS, the card's own tune | **187.6** | 2.28 | **1,172.1** | **774.5** | **1,299.8** | 4,733 | [issue #58](https://github.com/iTroy0/Keyhole/issues/58) |
| Another RX 9070 16 GB (driver 32.0.32029.2010), Ryzen 7 9700X, 31 GB of RAM, 15 GB of VRAM asked for (`--vram-gb`) | 0.1.32, IQ2_XXS, the card's own tune | **231.8** | 2.30 | **996.0** | **831.9** | **1,197.3** | 6,073 | [issue #77](https://github.com/iTroy0/Keyhole/issues/77) |
| RX 9070 XT 16 GB (driver 32.0.32031.5009), Ryzen 7 9800X3D, 31 GB of RAM | 0.1.32, IQ3_XXS, the card's own tune | **180.9** | 2.28 | **742.8** | **338.8** | **1,435.4** | 4,733 | [issue #66](https://github.com/iTroy0/Keyhole/issues/66) |
| RX 9070 XT 16 GB (driver 32.0.32031.5009), Ryzen 7 5800X3D, 32 GB of RAM | 0.1.33, IQ3_XXS, the card's own tune, read with Faster reading | **135.1** | 2.28 | **1,267.4** | **531.9** | **3,613.1** | 4,530 | [issue #82](https://github.com/iTroy0/Keyhole/issues/82) |
| RX 9070 XT 16 GB (Mesa 26.3.2), Ryzen 9 5900X, 31 GB of DDR4, Linux, 4.0 GB of VRAM held by other programs | 0.1.36, IQ3_XXS, the defaults, read with Faster reading | **117.3** | 2.28 | **780.3** | **369.7** | **3,212.1** | 3,769 | [cards.md](cards.md#muse-glimmer-and-the-newer-16-bit-reads-on-an-rx-9070-xt-under-linux-2027-01-01) |
| RX 7900 GRE 16 GB (driver 32.0.32031.5009), Core i5-12600KF, 64 GB of RAM | 0.1.33, IQ3_XXS, the defaults, which the card's own tune found best, read with Faster reading | **132.1** | 2.28 | **948.2** | **469.2** | **2,973.7** | 4,729 | [issue #96](https://github.com/iTroy0/Keyhole/issues/96) |
| RX 7900 XT 20 GB, Ryzen 9 9900X, 60 GB of RAM, Linux | 0.1.33, IQ3_S, the family's built-in shapes | **194.8** | 2.20 | **1,227.7** | **761.3** | **1,410.7** | 6,110 | [issue #109](https://github.com/iTroy0/Keyhole/issues/109) |
| Radeon Vega Frontier Edition 16 GB (driver 31.0.21927.6001), Core i5-9600K, 16 GB of RAM, Windows 10 | 0.1.32, IQ3_XXS | **29.9** | 2.28 | **94.2** | **71.1** | **111.6** | 4,330 | [issue #56](https://github.com/iTroy0/Keyhole/issues/56#issuecomment-8182593908) |
| The same PC | 0.1.32, IQ3_XXS, the card's own tune | **31.5** | 2.28 | – | **89** | **184** | 4,323 | [issue #56](https://github.com/iTroy0/Keyhole/issues/56#issuecomment-8184589343) |
| RX 9070 XT 16 GB (driver 32.0.32031.5009), Core Ultra 7 265K, 47 GB of RAM | 0.1.28, IQ3_XXS, 1,500 tokens written | **154.7** | 1.95 | **854.3** | **586.1** | **1,365.5** | 4,364 | [issue #40](https://github.com/iTroy0/Keyhole/issues/40) |
| RX 7900 GRE 16 GB, Ryzen 7 9700X, 31 GB of RAM, Linux | 0.1.29 with #47, IQ2_S, 1,500 tokens written | **177.1** | – | **1,112.4** | **817.1** | **1,305.5** | 5,383 | [pull request #47](https://github.com/iTroy0/Keyhole/pull/47) |

The RX 9070 is the first of its kind here. Its tune saves 2.2% of the GPU's time in writing and 5.7% in reading, and 82 of its 108 shapes are those an RX 9070 XT's tune kept
([issue #41](https://github.com/iTroy0/Keyhole/issues/41)). It writes 3% faster than the reference PC on 0.1.29 and reads the long prompt 21% slower, with 131 fewer experts in VRAM; why it reads slower is not known.

The RX 9070 XT of 0.1.32 holds as many experts in VRAM as that RX 9070 and read the pieces of 300 less than half as fast. Its drive gave 1.19 GB/s at the load, the RX 9070's 5.90, and the same PC's 5.89 at the load of a file of Qwen4-35B-A3B: the likely cause, not checked.

The two runs of 0.1.33 show what the processor does. Their reads are with [Faster reading](../docs/modes.md#faster-reading); the text they write, and its speed, are exact mode's. The RX 7900 GRE beside a Core i5-12600KF is the reference PC's card and writes 132.1 tokens a second for 182.6: of a token the card takes 2.5 ms and the processor 4.3, for the 17.6% of the experts' picks that it computes. The RX 9070 XT beside a Ryzen 7 5800X3D takes 2.0 ms and its processor 4.6, for 19.8% of the picks; beside a Ryzen 7 9800X3D such a card took 2.3 ms and the processor 2.1, for 17.5%, and it wrote 174.6 ([issue #86](https://github.com/iTroy0/Keyhole/issues/86)). Neither of the two slower processors has AVX-512. That alone costs the reference PC 11% (above, 131 for 148); what else does was not measured.

The RX 7900 XT is the first of its kind here. With 20 GB it holds 6,110 experts of the larger IQ3_S and has 87.9% of the picks in VRAM, the processor the other 12.1%, and none come from the drive.

The Vega's tune saves 12.2% of the GPU's time in writing and 16.1% in reading. A tune before it ended without a result, because one read gave other numbers a second time ([cards.md](cards.md#cards-before-rdna-a-hand-off-that-did-not-wait-2026-12-29)).

**After long prompts**: the first 1,060, 6,579 and 12,177 tokens of a recorded coding session, not tracked, and 300 tokens written after each, the most likely one every time.

```
MN=models/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf     # or $MG-IQ3_XXS.gguf
MG=models/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO
MH=models/NemoChonk-Nano-95B-A7B-Preview-GGUF/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf
env KEYHOLE_SPARE_GB=0.6 $E run $MN $F/nemo-warm-1200.bin PROMPT.bin --tokens 300 --ctx 131072 --ram-gb 21 --head $MH
```

| File | Prompt, tokens | Read, tok/s | 300 tokens written after it, tok/s | Tokens a pass |
|---|---:|---:|---:|---:|
| IQ3_XXS (37.0 GB) | 1,060 | 1,061.4 | 133.8 | 1.48 |
|  | 6,579 | 1,351.9 | 183.2 | 3.00 |
|  | 12,177 | 1,373.2 | 154.8 | 2.11 |
| IQ2_XXS (28.1 GB) | 1,060 | 1,237.0 | 149.8 | 1.39 |
|  | 6,579 | 1,394.7 | 220.9 | 3.03 |
|  | 12,177 | 1,412.9 | 179.1 | 2.10 |
| IQ2_XS (31.1 GB) | 1,060 | 1,224.9 | 149.5 | 1.47 |
|  | 6,579 | 1,407.5 | 205.8 | 2.91 |
|  | 12,177 | 1,426.9 | 168.8 | 2.00 |
| IQ2_S (34.1 GB) | 1,060 | 1,120.2 | 145.9 | 1.58 |
|  | 6,579 | 1,379.5 | 193.1 | 3.00 |
|  | 12,177 | 1,405.4 | 162.6 | 2.13 |
| IQ3_S (40.0 GB) | 1,060 | 923.2 | 116.4 | 1.44 |
|  | 6,579 | 1,388.1 | 153.0 | 3.00 |
|  | 12,177 | 1,418.6 | 129.9 | 1.99 |
| UD-Q4_K_XL (53.4 GB) | 1,060 | 324.9 | 62.9 | 1.65 |
|  | 6,579 | 1,229.8 | 72.8 | 3.00 |
|  | 12,177 | 1,347.3 | 65.0 | 2.04 |

One run each on 2026-12-26. The loads took 15 to 25 s (`loaded in ... s`), a file's first one some 10 to 20 s more, while the graphics driver compiles its kernels. The command prints for the prompt and for the
reply the share of the picks that came from VRAM, RAM and the drive, and the milliseconds a token waited for each.

## Muse Glimmer 1.5 30B

Its two files in the same test on the reference PC, with the commands, are in [glimmer.md](glimmer.md#what-holds-now). Other PCs, by the app's Benchmark tab:

| PC | Release, file | Writing, tok/s | Tokens a pass | The code prompt, tok/s | Pieces of 300, tok/s | A long read of 16,384, tok/s | Blocks in VRAM | Record |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Radeon RX 9070 XT 16 GB (driver 32.0.32031.5009), Ryzen 7 5700X3D, 24 GB of RAM, Windows 11 | 0.1.36, GSQ-RCO-IQ3_XXS, read and written with Faster reading | **257.6** | 6.72 | **1,345.4** | **1,021.3** | **1,430.4** | 52 of 52 | [issue #129](https://github.com/iTroy0/Keyhole/issues/129) |
| Radeon RX 9070 XT 16 GB (driver 32.0.32031.5009), Ryzen 7 7800X3D, 31 GB of RAM, Windows 11 | 0.1.36, GSQ-RCO-IQ3_XXS, read and written with Faster reading | **257.7** | 6.72 | **1,307.3** | **1,008.6** | **1,413.8** | 52 of 52 | [issue #135](https://github.com/iTroy0/Keyhole/issues/135) |
| Another Radeon RX 9070 16 GB (driver 32.0.32031.5009), Ryzen 7 9700X, 31 GB of RAM, Windows 11 | 0.1.36, GSQ-RCO-IQ3_XXS, read and written with Faster reading | **254.4** | 6.72 | **1,117.7** | **811.2** | **1,187.7** | 52 of 52 | [issue #138](https://github.com/iTroy0/Keyhole/issues/138) |
| Radeon RX 6900 XT 16 GB (driver 32.0.21045.29003), Ryzen 5 5600, 16 GB of RAM, Windows 11 | 0.1.36, GSQ-RCO-IQ3_XXS, prompts read in 8 bits | **106.7** | 4.93 | **411.1** | **404.8** | **382.8** | 52 of 52 | [issue #142](https://github.com/iTroy0/Keyhole/issues/142) |
| Radeon RX 6800 XT 16 GB, held to 150 W (driver 32.0.21045.35002), Core i3-12100F, 32 GB of RAM, Windows 11 | 0.1.34, GSQ-RCO-IQ3_XXS, prompts read in 8 bits | **94.1** | 4.81 | **292.4** | **292.1** | **279.5** | 52 of 52 | [issue #137](https://github.com/iTroy0/Keyhole/issues/137) |
| Radeon RX 9070 16 GB (driver 32.0.32031.5009), Ryzen 7 9700X, 32 GB of RAM, Windows 11 | 0.1.36, GSQ-RCO-IQ3_XXS, read and written with Faster reading | **235.3** | 6.72 | **1,091.0** | **809.2** | **1,057.7** | 52 of 52 | [issue #117](https://github.com/iTroy0/Keyhole/issues/117) |
| Radeon 780M, integrated in a Ryzen 7 8745H (driver 32.0.32031.5009), 48 GB of RAM (the GPU up to 30 GB of it), Windows 11 | 0.1.35, GSQ-RCO-IQ3_XXS, read and written with Faster reading | **26.8** | 6.12 | **166.9** | **132.1** | **172.9** | 52 of 52 | [issue #118](https://github.com/iTroy0/Keyhole/issues/118) |
| Radeon Vega Frontier Edition 16 GB (driver 31.0.21927.6001), Core i5-9600K, 16 GB of RAM, Windows 10 | 0.1.35, GSQ-RCO-IQ3_XXS, prompts read in 8 bits | **26.4** | 4.61 | **61.0** | **60.0** | **57.8** | 52 of 52 | [issue #88](https://github.com/iTroy0/Keyhole/issues/88) |
| RX 9070 XT 16 GB (Mesa 26.3.2), Ryzen 9 5900X, 31 GB of DDR4, Linux, 3.8 GB of VRAM held by other programs | 0.1.36, GSQ-RCO-IQ2_XS, read and written with Faster reading | **328.4** | 7.98 | **1,626.6** | **1,331.6** | **1,663.2** | 52 of 52 | [cards.md](cards.md#muse-glimmer-and-the-newer-16-bit-reads-on-an-rx-9070-xt-under-linux-2027-01-01) |
| The same PC | 0.1.36, GSQ-RCO-IQ3_XXS, read and written with Faster reading | **162.0** | 6.71 | **1,516.5** | **1,185.3** | **1,605.4** | 51 of 52 | [cards.md](cards.md#muse-glimmer-and-the-newer-16-bit-reads-on-an-rx-9070-xt-under-linux-2027-01-01) |
| The same PC | 0.1.36, GSQ-RCO-IQ3_XXS, without Faster reading | **84.4** | 5.14 | **310.4** | **256.0** | **223.0** | 50 of 52 | [cards.md](cards.md#muse-glimmer-and-the-newer-16-bit-reads-on-an-rx-9070-xt-under-linux-2027-01-01) |

The RX 9070 XT's IQ3_XXS rows are of a card that the desktop left too little room: with all 52 blocks in VRAM, at a context of 8,192, it writes the same reply at 257 tok/s.

On the RX 9000 cards the draft model's guesses are kept as often in both, 6.72 tokens a pass; without the draft model the RX 9070 XT wrote 52.5 tokens a second, a pass each. Without Faster reading the RX 9070 wrote the reply at 156.8
(0.1.35, 5.02 tokens a pass).

The Radeon 780M takes 182 ms for a written run without the drafts, in which it reads the model's 13 GB once from the PC's RAM: some 70 GB a second, near all that such RAM gives. So the smaller file is the faster one there: GSQ-RCO-IQ2_XS wrote at 37.7 on the same PC, with 7.83 tokens a pass. The Vega is limited by its chip ([why, and how it was before](glimmer.md#on-a-card-without-the-instruction-for-four-bytes)).

## How to repeat one

**The quickest:** the app's **Benchmark** tab, or `node app/bench.mjs` from a terminal, runs the
Qwen4-35B-A3B test above on your PC and gives a report to share ("Other PCs").

**From a terminal**, on a fresh clone with the model downloaded ([setup.md](../docs/setup.md), steps 1 to 5), with the tracked
fixtures and `ENV` from "Qwen4-35B-A3B" above:

```
E=engine/target/release/keyhole-engine.exe
F=engine/fixtures
MUX=models/Qwen4-35B-A3B-UD-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
HEAD4Q=models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf
MFLASH=models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf
env $ENV $E run $MUX $F/qwen4-35b-warm-wiki-1200.bin $F/qwen-code-prompt.bin --tokens 3000 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8   # 325.74 tok/s on 0.1.30
$E tokcheck $MFLASH $F/qwen-texts.bin                              # every text of the fixture (329 of 329) cut into tokens as llama.cpp cuts them
$E servecheck $MFLASH $F/qwen-requests.json $F/qwen-requests.bin   # 27 of 27 requests rendered as llama.cpp renders them
env KEYHOLE_SPARE_GB=0.6 KEYHOLE_MMA=0 $E run $MFLASH $F/qwen-warm-wiki-1200.bin $F/qwen-code-prompt.bin --tokens 3000 --ctx 32768 --ram-gb 24 --no-wait 0 --head models/Qwen3.8-Flash-Next-GGUF/mtp-Qwen3.8-Flash-Next-Q4_0.gguf   # 52.25 tok/s on 0.1.15
```

The code prompt is the first 4,200 bytes of an earlier `engine/src/tiers.rs`. `KEYHOLE_TIMES=1` prints, before the
tok/s, the experts in VRAM, the picks by tier and the GPU's clock: compare those first. Never waiting, other experts in
VRAM write another text, and the text moves the tok/s (`results/quality.md`, "What a token that never waits still
waits for").

**Your own session's speed**, from the engine's log, `results/cache/code.log` (the app empties it at each start and
keeps the last one in `results/cache/logs`: [app.md](../docs/app.md)). It holds counts and seconds, never what was said:

```
python -I lab/logparts.py results/cache/code.log                               # a table by context length
grep -E '^(msg_|chatcmpl-)[0-9]+: [0-9]+ prompt tokens' results/cache/code.log   # a line a request: prompt tokens, kept, run in s, written in s, how it ended
awk 'match($0, /; [0-9]+ written in [0-9.]+ s/) { split(substr($0, RSTART + 2, RLENGTH - 2), f, " "); w += f[1]; s += f[4] } END { printf "%d tokens in %.0f s = %.1f tok/s\n", w, s, w / s }' results/cache/code.log
```

**llama.cpp on the same file.** Download `llama-b13358-bin-win-vulkan-x64.zip` from llama.cpp's release b13358 on
GitHub (SHA-256 `08af870f7cb0737cbf145788b9729a9685e4712ef1579928b710ee9ca75af2b8`), unpack it into
`tools/llama.cpp/b13358-vulkan`, then run the `llama-bench` lines above.
