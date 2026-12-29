# Benchmarks

Tokens a second, in exact mode, as the app starts each file. **Writes** is 3,000 tokens of code, **reads** a prompt of 16,384 tokens.

<!-- One row a graphics card, its newest report: a new one takes the old one's place. Every run that was sent stays in results/benchmarks.md. -->

## Qwen4-35B-A3B

With UD-IQ4_XS, 32 GB, the app's default:

| Graphics card | Processor | RAM | Writes | Reads | Keyhole |
|---|---|---:|---:|---:|---|
| RX 7900 XTX 24 GB | Ryzen 9 7950X | 64 GB | **419** | **2,989** | [0.1.27](https://github.com/iTroy0/Keyhole/issues/29#issuecomment-8074948712) |
| RX 9070 XT 16 GB | Ryzen 7 9800X3D | 32 GB | **359** | **2,704** | [0.1.27](https://github.com/iTroy0/Keyhole/issues/39) |
| RX 7900 GRE 16 GB | Ryzen 7 7800X3D | 32 GB | **326** | **2,163** | 0.1.30 |
| RX 7800 XT 16 GB | Intel, 16 threads, 2.6 GHz | 32 GB | **270** | **1,692** | [0.1.30](https://github.com/iTroy0/Keyhole/issues/54) |
| RX 6950 XT 16 GB | Ryzen 7 5700X | 32 GB | **181** | **928** | [0.1.30](https://github.com/iTroy0/Keyhole/issues/45#issuecomment-8145701547) |
| Radeon 890M, integrated | Ryzen AI 9 HX PRO 370 | 96 GB | **47** | – | [0.1.18](https://github.com/iTroy0/Keyhole/issues/17#issuecomment-7823217281) |
| Radeon 740M, integrated, with UD-Q2_K_XL | Ryzen 5 220 | 32 GB | **19** | **65** | [0.1.26](https://github.com/iTroy0/Keyhole/issues/37) |

By file, on the RX 7900 GRE:

| File | Writes | Reads | Keyhole |
|---|---:|---:|---|
| **UD-IQ4_XS**, 32 GB | **326** | **2,163** | 0.1.30 |
| UD-Q4_K_XL, 36 GB | **318** | **2,124** | 0.1.26 |
| UD-Q5_K_M, 42 GB | **272** | **1,994** | 0.1.26 |
| UD-Q6_K_XL, 52 GB | **225** | **2,003** | 0.1.26 |

## NemoChonk-Nano-95B-A7B

With GSQ-RCO-IQ3_XXS, 37 GB:

| Graphics card | Processor | RAM | Writes | Reads | Keyhole |
|---|---|---:|---:|---:|---|
| RX 9070 16 GB | Ryzen 7 9700X | 32 GB | **188** | **1,300** | [0.1.30](https://github.com/iTroy0/Keyhole/issues/58) |
| RX 7900 GRE 16 GB | Ryzen 7 7800X3D | 32 GB | **183** | **1,648** | 0.1.29 |

## Faster reading

An experimental switch for Qwen4-35B-A3B, off by default, new in 0.1.31 ([what it does](modes.md#faster-reading-experimental)). A chat's messages, read with UD-IQ4_XS on the RX 7900 GRE:

| Tokens read | Exact | Faster reading | |
|---:|---:|---:|---:|
| 1,305 | 2,453 | **3,205** | +31% |
| 4,691 | 2,508 | **3,620** | +44% |
| 55,561 | 2,533 | **3,639** | +44% |

## Beside llama.cpp

Qwen4-35B-A3B on the RX 7900 GRE, llama.cpp b13358 on Vulkan at its best placement. **Reads** is a tool's result of 1,200 tokens here:

| File | Keyhole writes | llama.cpp writes | Keyhole reads | llama.cpp reads |
|---|---:|---:|---:|---:|
| UD-IQ4_XS | **326** (5.9x) | 55 | **1,528** (3.6x) | 420 |
| UD-Q4_K_XL | **318** (7.2x) | 44 | **1,283** (2.9x) | 442 |
| UD-Q5_K_M | **272** (7.4x) | 37 | **1,346** (4.5x) | 297 |
| UD-Q6_K_XL | **225** (6.5x) | 34 | **1,170** (7.0x) | 166 |

A prompt of 100,000 tokens with UD-IQ4_XS: **2,276** (11.6x) and 197.

## Add your PC

**Measure this PC** on the app's Engine page takes a minute or two, and **Share on GitHub** there fills in the report. In a terminal: `node app/bench.mjs`.

Every run of every PC, the other files, Qwen3.8-Flash-Next, the commands and what explains the differences: **[the full record](../results/benchmarks.md)**.
