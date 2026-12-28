# Benchmarks

Tokens a second, on one PC unless a row says another: **RX 7900 GRE 16 GB, Ryzen 7 7800X3D, 32 GB of RAM, Windows 11.** The
commands, the records and what explains the differences: [results/benchmarks.md](../results/benchmarks.md).

**One test for Qwen4-35B-A3B and NemoChonk-Nano**, the one that **Measure this PC** on the app's Engine page runs on yours: 3,000 tokens of code
written behind a prompt of 1,354 tokens, a tool's result of 1,200 tokens read in pieces of 300, and a long prompt of 16,384
tokens read, at a context of 32,768.

[Qwen4-35B-A3B](#qwen4-35b-a3b) · [NemoChonk-Nano-95B-A7B](#nemochonk-nano-95b-a7b) · [Qwen3.8-Flash-Next](#qwen38-flash-next) ·
[Other PCs](#other-pcs) · [The reference PC](#the-reference-pc) · [How to repeat one](#how-to-repeat-one)

## Qwen4-35B-A3B

Exact, with its drafting head.

| File | Writes code | Reads the code prompt | Reads a tool's result | Reads 16,384 tokens | Keyhole |
|---|---:|---:|---:|---:|---|
| **UD-IQ4_XS**, 32 GB | **326** | 942 | 1,528 | **2,163** | 0.1.30 |
| UD-Q4_K_XL, 36 GB | **318** | 929 | 1,283 | **2,124** | 0.1.26 |
| UD-Q5_K_M, 42 GB | **272** | 808 | 1,346 | **1,994** | 0.1.26 |
| UD-Q6_K_XL, 52 GB | **225** | 781 | 1,170 | **2,003** | 0.1.26 |

llama.cpp b13358 (Vulkan, its best placement) on the same files, and how many times as fast Keyhole is:

| File | llama.cpp writes | Keyhole | llama.cpp reads a tool's result | Keyhole |
|---|---:|---:|---:|---:|
| UD-IQ4_XS | 55 | **5.9x** | 420 | **3.6x** |
| UD-Q4_K_XL | 44 | **7.2x** | 442 | **2.9x** |
| UD-Q5_K_M | 37 | **7.4x** | 297 | **4.5x** |
| UD-Q6_K_XL | 34 | **6.5x** | 166 | **7.0x** |

A prompt of 100,000 tokens, with UD-IQ4_XS: Keyhole 0.1.26 reads it at 2,276 and llama.cpp at 197, so Keyhole is **11.6x** as fast there.

In a chat, with UD-IQ4_XS:

| | |
|---|---:|
| Replies of 800 tokens, drawn as a chat draws them | **204** |
| Tool calls, 113,000 tokens into the chat | **300** |
| A chat of 125,000 tokens opened again, with **Keep long chats ready** | **0.9 s**, for 62 s read again |

## NemoChonk-Nano-95B-A7B

Exact, with its drafting head. Its code is drawn as a chat draws it, with one seed. Not run on llama.cpp.

| File | Writes code | Reads the code prompt | Reads a tool's result | Reads 16,384 tokens | Keyhole |
|---|---:|---:|---:|---:|---|
| **GSQ-RCO-IQ3_XXS**, 37 GB | **183** | 1,384 | 767 | **1,648** | 0.1.29 |

Its other files were measured over five ordinary requests, among them a class, a page written with a tool and a review of two
files. There IQ3_XXS writes 153 on 0.1.29, and on 0.1.28 IQ2_XXS (28 GB) wrote 171, IQ2_XS (31 GB) 164, IQ2_S (34 GB) 156, IQ3_S (40 GB) 127 and
UD-Q4_K_XL (53 GB) 63 ([the record](../results/benchmarks.md#nemochonk-nano-95b-a7b)).

## Qwen3.8-Flash-Next

Keyhole 0.1.15 and llama.cpp b13358 on the same file, IQ4_NL, 102 GB.

| Mode | Writes | llama.cpp | | Reads the prompt | llama.cpp | |
|---|---:|---:|---:|---:|---:|---:|
| Never waiting, the default: close to exact | **52** | 5.4 | **9.7x** | **196** | 17.6 | **11x** |
| Exact | **30** | 5.4 | **5.5x** | **198** | 17.6 | **11x** |

## Other PCs

What people sent from their own PCs with **Measure this PC**, the latest run of each, the fastest first. Yours is welcome: **Share on GitHub**
in the app fills in the report.

With UD-IQ4_XS of Qwen4-35B-A3B:

| PC | Writes | Reads a code prompt | Reads a tool's result | Reads 16,384 tokens | Keyhole |
|---|---:|---:|---:|---:|---|
| **RX 7900 XTX 24 GB**, Ryzen 9 7950X | **419** | 2,989 | 1,962 | 2,989 | [0.1.27](https://github.com/iTroy0/Keyhole/issues/29#issuecomment-8074948712) |
| **RX 9070 XT 16 GB**, Ryzen 7 9800X3D, 31 GB of RAM | **359** | 1,508 | 1,655 | 2,704 | [0.1.27](https://github.com/iTroy0/Keyhole/issues/39) |
| **RX 9070 XT 16 GB**, Ryzen 7 9800X3D, 63 GB of RAM | **337** | 1,482 | 1,343 | – | [0.1.21](https://github.com/iTroy0/Keyhole/issues/14#issuecomment-7876504961) |
| **RX 9070 XT 16 GB**, Core Ultra 7 265K | **336** | 1,232 | 1,178 | 2,571 | [0.1.26](https://github.com/iTroy0/Keyhole/issues/30#issuecomment-8043755729) |
| RX 7900 GRE 16 GB, Ryzen 7 7800X3D: the reference PC | **326** | 942 | 1,528 | 2,163 | 0.1.30 |
| **RX 9070 XT 16 GB**, Ryzen 9 5900X, DDR4, Linux | **274** | 899 | 1,163 | – | [0.1.20](https://github.com/iTroy0/Keyhole/issues/24) |
| **RX 7800 XT 16 GB**, its power limit 10% lower, a 2.6 GHz Intel processor of 16 threads, DDR4 | **270** | 402 | 1,179 | 1,692 | [0.1.30](https://github.com/iTroy0/Keyhole/issues/54) |
| **RX 6950 XT 16 GB**, Ryzen 7 5700X | **181** | 757 | 853 | 928 | [0.1.30](https://github.com/iTroy0/Keyhole/issues/45#issuecomment-8145701547) |
| **Radeon 890M**, integrated, Ryzen AI 9 HX PRO 370, 96 GB of RAM, Linux | **47** | 187 | 111 | – | [0.1.18](https://github.com/iTroy0/Keyhole/issues/17#issuecomment-7823217281) |

With another of its files:

| PC | File | Writes | Reads a code prompt | Reads a tool's result | Reads 16,384 tokens | Keyhole |
|---|---|---:|---:|---:|---:|---|
| **RX 7900 XTX 24 GB**, Ryzen 9 7950X | UD-Q4_K_XL | **352** | 902 | 1,582 | 2,474 | [0.1.24](https://github.com/iTroy0/Keyhole/issues/29) |
| **RX 7800 XT 16 GB**, its power limit 10% lower, a 2.6 GHz Intel processor of 16 threads, DDR4 | Q8_0 with experts in IQ4_NL | **303** | 384 | 590 | 1,406 | [0.1.30](https://github.com/iTroy0/Keyhole/issues/55) |
| The same PC | UD-Q5_K_M | **143** | 310 | 1,018 | 1,431 | [0.1.28](https://github.com/iTroy0/Keyhole/issues/44) |
| **Radeon 890M**, integrated, Ryzen AI 9 HX PRO 370, 62 GB of RAM, Linux | UD-IQ2_XXS | **73** | 282 | 254 | 262 | [0.1.22](https://github.com/iTroy0/Keyhole/issues/17#issuecomment-7915450344) |
| **Radeon 890M**, the same processor, one 48 GB module of RAM, Linux | UD-IQ2_XXS | **41** | 205 | 195 | 179 | [0.1.22](https://github.com/iTroy0/Keyhole/issues/28) |
| **Radeon 740M**, integrated, Ryzen 5 220, 31 GB of RAM | UD-Q2_K_XL | **19** | 78 | 45 | 65 | [0.1.26](https://github.com/iTroy0/Keyhole/issues/37) |

The 740M copied a part of its reply from its own context, which is faster than writing it anew. Earlier runs, drivers, tunes and what explains the differences:
[results/benchmarks.md](../results/benchmarks.md#other-pcs).

With a file of NemoChonk-Nano-95B-A7B. Up to release 0.1.29 its test was another, 1,500 tokens of an answer and a long prompt of 15,822 tokens, so these do not
compare with the table above; in that test GSQ-RCO-IQ3_XXS gave 149, 1,039, 553 and 1,369 on the reference PC with 0.1.28:

| PC | File | Writes | Reads a code prompt | Reads a tool's result | Reads 15,822 tokens | Keyhole |
|---|---|---:|---:|---:|---:|---|
| **RX 7900 GRE 16 GB**, Ryzen 7 9700X, 31 GB of RAM, Linux | GSQ-RCO-IQ2_S | **177** | 1,112 | 817 | 1,306 | [0.1.29 with #47](https://github.com/iTroy0/Keyhole/pull/47) |
| **RX 9070 XT 16 GB**, Core Ultra 7 265K, 47 GB of RAM | GSQ-RCO-IQ3_XXS | **155** | 854 | 586 | 1,366 | [0.1.28](https://github.com/iTroy0/Keyhole/issues/40) |

## The reference PC

| Part | |
|---|---|
| GPU | AMD Radeon RX 7900 GRE, 16 GB, at its default clocks, through Vulkan |
| CPU | AMD Ryzen 7 7800X3D, AVX-512 |
| RAM | 32 GB of DDR5-6000, two channels |
| Drive | Fanxiang S790, 2 TB, NVMe |
| OS | Windows 11 |

What each part was measured at: [results/benchmarks.md](../results/benchmarks.md#the-reference-pc).

## How to repeat one

**Measure this PC** on the app's Engine page, or `node app/bench.mjs` in a terminal: about a minute with UD-IQ4_XS, and a report to share. Every
other number's command, llama.cpp's among them: [results/benchmarks.md](../results/benchmarks.md#how-to-repeat-one).
