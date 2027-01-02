# Benchmarks

Tokens a second, in exact mode, as the app starts each file. **Writes** is 3,000 tokens of code, **reads** a prompt of 16,384 tokens, with
[Faster reading](modes.md#faster-reading) on the cards that have it for the model. \* was read without it. Of two releases the second is the read's.

<!-- One row a graphics card, its newest report: a new one takes the old one's place. Every run that was sent stays in results/benchmarks.md.
     The rows of the two tables of graphics cards are app/cards.json's, which the app's Benchmark tab shows too: change them there, then run node docs/numbers.mjs. -->

## Qwen4-35B-A3B

With UD-IQ4_XS, 32 GB, the app's default:

| Graphics card | Writes | Reads | Processor | RAM | Keyhole |
|---|---:|---:|---|---:|---|
| RX 7900 XTX 24 GB | **419** | **2,989**\* | Ryzen 9 7950X | 64&nbsp;GB | [0.1.27](https://github.com/iTroy0/Keyhole/issues/29#issuecomment-8074948712) |
| RX 9070 XT 16 GB | **380** | **4,063** | Ryzen 7 7800X3D | 32&nbsp;GB | [0.1.36](https://github.com/iTroy0/Keyhole/issues/136) |
| Radeon AI PRO R9700 32 GB | **376** | **3,504** | Ryzen 7 9700X | 64&nbsp;GB | [0.1.36](https://github.com/iTroy0/Keyhole/issues/134) |
| RX 9070 16 GB | **347** | **3,308** | Ryzen 7 9700X | 32&nbsp;GB | [0.1.32](https://github.com/iTroy0/Keyhole/issues/65) |
| RX 7900 GRE 16 GB | **326** | **3,065** | Ryzen 7 7800X3D | 32&nbsp;GB | 0.1.30, 0.1.34 |
| RX 7800 XT 16 GB | **270** | **2,325** | Intel, 16 threads, 2.6 GHz | 32&nbsp;GB | [0.1.30](https://github.com/iTroy0/Keyhole/issues/54), [0.1.32](https://github.com/iTroy0/Keyhole/issues/67) |
| RX 6950 XT 16 GB | **181** | **928** | Ryzen 7 5700X | 32&nbsp;GB | [0.1.30](https://github.com/iTroy0/Keyhole/issues/45#issuecomment-8145701547) |
| RX 6900 XT 16 GB | **165** | **966** | Ryzen 5 5600 | 16&nbsp;GB | [0.1.36](https://github.com/iTroy0/Keyhole/issues/143) |
| RX 6800 16 GB | **155** | **724** | Ryzen 7 5800X | 32&nbsp;GB | [0.1.32](https://github.com/iTroy0/Keyhole/issues/75) |
| Vega Frontier Edition 16 GB | **86** | **380** | Core i5-9600K | 16&nbsp;GB | [0.1.32](https://github.com/iTroy0/Keyhole/issues/56#issuecomment-8181797590) |
| Radeon 780M | **53** | **326** | Ryzen 7 8745H | 48&nbsp;GB | [0.1.34](https://github.com/iTroy0/Keyhole/issues/118) |
| Radeon 890M | **47** | – | Ryzen AI 9 HX PRO 370 | 96&nbsp;GB | [0.1.18](https://github.com/iTroy0/Keyhole/issues/17#issuecomment-7823217281) |
| Radeon 740M, UD-Q2_K_XL | **19** | **65** | Ryzen 5 220 | 32&nbsp;GB | [0.1.26](https://github.com/iTroy0/Keyhole/issues/37) |

The R9700 was held to 210 W; its stock limit is 300.

By file, on the RX 7900 GRE:

| File | Writes | Reads | Keyhole |
|---|---:|---:|---|
| **UD-IQ4_XS**, 32 GB | **326** | **3,065** | 0.1.30, 0.1.34 |
| UD-Q4_K_XL, 36 GB | **318** | **2,124**\* | 0.1.26 |
| UD-Q5_K_M, 42 GB | **272** | **2,765** | 0.1.26, 0.1.34 |
| UD-Q6_K_XL, 52 GB | **225** | **2,003**\* | 0.1.26 |

## NemoChonk-Nano-95B-A7B

With GSQ-RCO-IQ3_XXS, 37 GB:

| Graphics card | Writes | Reads | Processor | RAM | Keyhole |
|---|---:|---:|---|---:|---|
| RX 7900 XT 20 GB, GSQ-RCO-IQ3_S | **195** | **1,411**\* | Ryzen 9 9900X | 64&nbsp;GB | [0.1.33](https://github.com/iTroy0/Keyhole/issues/109) |
| RX 9070 16 GB | **188** | **1,300**\* | Ryzen 7 9700X | 32&nbsp;GB | [0.1.30](https://github.com/iTroy0/Keyhole/issues/58) |
| RX 7900 GRE 16 GB | **183** | **3,264** | Ryzen 7 7800X3D | 32&nbsp;GB | 0.1.29, 0.1.34 |
| RX 9070 XT 16 GB | **181** | **2,851** | Ryzen 7 9800X3D | 32&nbsp;GB | [0.1.32](https://github.com/iTroy0/Keyhole/issues/66), [0.1.33](https://github.com/iTroy0/Keyhole/issues/86) |
| Vega Frontier Edition 16 GB | **32** | **184** | Core i5-9600K | 16&nbsp;GB | [0.1.32](https://github.com/iTroy0/Keyhole/issues/56#issuecomment-8184589343) |

## Muse Glimmer 1.5 30B

With GSQ-RCO-IQ3_XXS, 13 GB. Of this model Faster reading writes the replies faster too:

| Graphics card | Writes | Reads | Processor | RAM | Keyhole |
|---|---:|---:|---|---:|---|
| RX 9070 XT 16 GB | **258** | **1,414** | Ryzen 7 7800X3D | 32&nbsp;GB | [0.1.36](https://github.com/iTroy0/Keyhole/issues/135) |
| RX 9070 16 GB | **254** | **1,188** | Ryzen 7 9700X | 32&nbsp;GB | [0.1.36](https://github.com/iTroy0/Keyhole/issues/138) |
| RX 7900 GRE 16 GB | **189** | **1,116** | Ryzen 7 7800X3D | 32&nbsp;GB | 0.1.35 |
| RX 6900 XT 16 GB | **107** | **383** | Ryzen 5 5600 | 16&nbsp;GB | [0.1.36](https://github.com/iTroy0/Keyhole/issues/142) |
| RX 6800 XT 16 GB | **94** | **280** | Core i3-12100F | 32&nbsp;GB | [0.1.34](https://github.com/iTroy0/Keyhole/issues/137) |
| Radeon 780M | **27** | **173** | Ryzen 7 8745H | 48&nbsp;GB | [0.1.35](https://github.com/iTroy0/Keyhole/issues/118#issuecomment-8287578398) |
| Vega Frontier Edition 16 GB | **26** | **58** | Core i5-9600K | 16&nbsp;GB | [0.1.35](https://github.com/iTroy0/Keyhole/issues/88#issuecomment-8287491357) |

By file, on the RX 7900 GRE:

| File | Writes | Reads | Keyhole |
|---|---:|---:|---|
| **GSQ-RCO-IQ3_XXS**, 13 GB | **189** | **1,116** | 0.1.35 |
| GSQ-RCO-IQ2_XS, 11 GB | **257** | **1,114** | 0.1.35 |

IQ2_XS writes another text in this test, one that the draft model guesses more easily: 6.3 tokens a pass for 4.6. A pass takes as long with either file.

## Faster reading

On by default since 0.1.34 ([what it does](modes.md#faster-reading)). A chat's messages on the RX 7900 GRE, read with Qwen4-35B-A3B's UD-IQ4_XS:

| Tokens read | Without | With | |
|---:|---:|---:|---:|
| 1,305 | 2,453 | **3,205** | +31% |
| 4,691 | 2,508 | **3,620** | +44% |
| 55,561 | 2,533 | **3,639** | +44% |

And with NemoChonk-Nano's GSQ-RCO-IQ3_XXS:

| Tokens read | Without | With | |
|---:|---:|---:|---:|
| 1,055 | 1,406 | **1,769** | +26% |
| 5,437 | 1,654 | **3,195** | +93% |
| 60,405 | 1,608 | **3,097** | +93% |

And with Muse Glimmer's GSQ-RCO-IQ3_XXS:

| Tokens read | Without | With | |
|---:|---:|---:|---:|
| 1,200 | 404 | **1,078** | 2.7 times |
| 16,384 | 379 | **1,088** | 2.9 times |

A card without such matrix units rounds Muse Glimmer's prompts to 8 bits: 548 for 379 on the same card.

An RX 9070 read a prompt of 16,384 tokens with Qwen4-35B-A3B at **3,308** for 2,273, +46% ([issue #65](https://github.com/iTroy0/Keyhole/issues/65)).

## Beside llama.cpp

Qwen4-35B-A3B on the RX 7900 GRE, llama.cpp b13358 on Vulkan at its best placement. **Reads** is a tool's result of 1,200 tokens here:

| File | Keyhole writes | llama.cpp writes | Keyhole reads | llama.cpp reads |
|---|---:|---:|---:|---:|
| UD-IQ4_XS | **326** (5.9x) | 55 | **1,528** (3.6x) | 420 |
| UD-Q4_K_XL | **318** (7.2x) | 44 | **1,283** (2.9x) | 442 |
| UD-Q5_K_M | **272** (7.4x) | 37 | **1,346** (4.5x) | 297 |
| UD-Q6_K_XL | **225** (6.5x) | 34 | **1,170** (7.0x) | 166 |

A prompt of 100,000 tokens with UD-IQ4_XS, without Faster reading: Keyhole reads it at **2,276** (11.6x), llama.cpp at 197.

## Add your PC

The app's **Benchmark** tab measures a file in about two minutes, and **Share on GitHub** there fills in the report. In a terminal: `node app/bench.mjs`.

Every run of every PC, the other files, Qwen3.8-Flash-Next, the commands and what explains the differences: **[the full record](../results/benchmarks.md)**.
