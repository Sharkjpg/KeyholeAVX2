![Keyhole, an inference engine: big models through a small door](assets/banners/keyhole/tiers-1280x320.png)

# Keyhole

**Big mixture-of-experts models on one gaming PC, at 3 to 13 times llama.cpp's writing speed.**

[![Buy me a coffee](https://img.shields.io/badge/Buy_me_a_coffee-support_Keyhole-FFDD00?style=for-the-badge&logo=buymeacoffee&logoColor=black)](https://buymeacoffee.com/itroy0)

Keyhole is an inference engine written from scratch in Rust for one job: running mixture-of-experts
models far bigger than the GPU, fast, with output you can trust. On a 16 GB Radeon and 32 GB of RAM
it writes **145 tok/s** on Qwen4-35B-A3B and reads a 10,000-token prompt into it at **1,029 tok/s**,
and it writes **70 tok/s** on the 125-billion-weight Qwen3.8-Flash-Next, a 102 GB file. It comes
with an app that downloads the model, starts the engine and lets the model work in your folder.

- **3.2x llama.cpp on Qwen4-35B-A3B, 13x on Qwen3.8-Flash-Next** (7x in its exact mode): same PC, same
  files, same prompt.
- **Exact.** In exact mode every expert the model picks matches a 32-bit reference implementation of
  the model, the same prompt gives the same text on every run, and no speed trick changes a token.
  Qwen4-35B-A3B runs exact by default.
- **A 102 GB model on a 16 GB card.** Experts live in VRAM, RAM and on the SSD, each where it pays.
- **One app for all of it.** Download (each file checked by SHA-256), start, chat, and watch the
  model's work in a live preview. Claude Code and any OpenAI- or Anthropic-API program can use the
  engine too.

## Speed against llama.cpp

One sitting on one PC on 2026-12-05 (Radeon RX 7900 GRE 16 GB, Ryzen 7 7800X3D, 32 GB DDR5, NVMe SSD, Windows 11),
the same model files, the same 1,354-token code prompt, the most likely token each time. llama.cpp
is build b12977 on Vulkan, at the best of the placements it offers that we tried: its automatic fit,
and experts kept on the CPU layer by layer.

| | Keyhole | llama.cpp | Keyhole is |
|---|---:|---:|---:|
| **Qwen4-35B-A3B** (UD-IQ4_XS, 32 GB): writing | **145.0 tok/s** | 45.5 tok/s | **3.2x faster** |
| Qwen4-35B-A3B: reading the prompt | 637 to 671 tok/s | 674 tok/s | level |
| **Qwen3.8-Flash-Next** (IQ4_NL, 102 GB): writing | **69.7 tok/s** | 5.3 tok/s | **13x faster** |
| Qwen3.8-Flash-Next: writing, exact mode | **37.0 tok/s** | 5.3 tok/s | **7x faster** |
| Qwen3.8-Flash-Next: reading the prompt | **176 to 183 tok/s** | 21.5 tok/s | **8x faster** |

Every Keyhole number here is exact output except Flash-Next's default mode, which stands in for
experts that only the SSD holds (below). llama.cpp's own drafting head made it slower on
Qwen4-35B-A3B (32.4 tok/s), so its number is without it. Every command, setting and raw output:
[results/vs-llamacpp.md](results/vs-llamacpp.md).

**Since that sitting**, 0.1.2 reads Qwen4-35B-A3B's prompts a third faster and writes 7% faster, the
model's arithmetic unchanged. On its 4-bit-experts file, 0.1.1's engine and 0.1.2's in one sitting,
each writing the same kept reply: a 10,000-token prompt read at **1,029 tok/s** for 768, the reply
written at **110 tok/s** for 102. A 100,000-token prompt reads in 101 s, and a scripted Claude Code
session writes at 164 tok/s. 0.1.3, against the build its round began from (0.1.2's engine) in one sitting, writes
the same reply at **114.7 tok/s** for 110.7 and at **102 tok/s** for 92.0 deep in a full context of 262,144
tokens, where a tool result of 256 to 1,024 tokens reads 28 to 35% faster and a long read 7.6% faster.
llama.cpp was not measured again ([results/qwen4-35b.md](results/qwen4-35b.md), "A second round on
reading and writing" and "A fourth round on reading and writing").

## How a token gets cheap

A mixture-of-experts model has many small networks, the experts, in each layer, and each token uses
only a few of them. Flash-Next has 512 experts a layer and a token uses 10: it reads 1.33 GB of the
experts' 68 GB, about 2%. The whole game is to have the right 2% close at hand, and never to wait.

```
  one layer of one token

   GPU, 16 GB                        CPU, 32 GB RAM                    NVMe SSD
   fixed weights, attention          the next most used experts,       every expert,
   the most used experts             computed where they sit           read on demand
        |                                  ^                                |
        |---- the token's expert picks --->|<---- an expert only here ------'
        |                                  |      (by default: stood in for)
        |<--------- the CPU's sum ---------'
        v
   the next layer
```

1. **Each expert where it pays.** The experts the text uses most sit in VRAM, the next ones in
   locked RAM, the rest on the SSD, and they trade places as the conversation moves on. On
   Qwen4-35B-A3B's UD-IQ4_XS, VRAM served 90% of a 600-token reply's expert picks
   ([results/quants.md](results/quants.md)).
2. **GPU and CPU at once, nothing copied.** In each layer the GPU computes the attention and its
   experts while the CPU computes the experts held in RAM, in place, with AVX-512 or AVX2 kernels
   written for each weight format. The two sums meet in the next layer. No expert crosses the PCIe
   bus to be computed.
3. **Several tokens a pass.** The model's own drafting head guesses the next tokens, and drafts are
   also copied from the context where a reply repeats it. The model checks every draft in one pass
   and keeps exactly the tokens it would have written anyway. On Qwen4-35B-A3B that is 145 tok/s
   instead of 104, with identical text.
4. **Never waiting for the drive** (Flash-Next's default mode). When a token picks an expert that
   only the SSD holds, the best expert already in memory stands in, and the token goes on: about
   6% of a session's picks ([results/now.md](results/now.md)). Exact mode waits for every expert
   instead, and is still 7x llama.cpp.
5. **Kernels made for these models.** Hand-written Vulkan kernels for every step of a layer, the
   router's top picks found in blocks, prompts read in large batches, and CPU kernels for IQ4_NL,
   IQ4_XS, the K-quants and Q8_0 that give the same bits on AVX-512 and AVX2.

[docs/architecture.md](docs/architecture.md) walks through a token in full, file by file.

## What sets it apart

- **Exact, and it proves it.** Keyhole is checked against a 32-bit reference of each model: all 2,208
  expert picks of the gate's tokens on Flash-Next, all 1,840 on Qwen4-35B-A3B, KL about 1e-9.
  llama.cpp's output is 7e-4 away from that reference on Flash-Next
  ([docs/benchmarks.md](docs/benchmarks.md)). The gates and the hashes they must print after every
  engine change are in [CONTRIBUTING.md](CONTRIBUTING.md).
- **The 4-bit model on a 32 GB PC.** An engine that keeps every expert in RAM, such as Strata, asks
  for 2- or 3-bit files of Flash-Next ([docs/prior-art.md](docs/prior-art.md)); Keyhole runs the
  4-bit file as it is published, with the SSD as a third tier.
- **AMD on Windows, through Vulkan.** No CUDA and no ROCm to install: the engine and the app are one
  folder.
- **Built for real work.** Claude Code, long sessions with the context kept between requests, tool
  calls, pictures, and an app that shows where every expert sits and how fast each reply was.

## The app

![The chat: the model reads, writes and runs things in its folder, with the page it builds live beside it](assets/screenshots/chat.png)

| Start: a file, its mode, and where its experts will sit on this PC | Models: each file checked by SHA-256, what fits this PC marked |
|---|---|
| ![The Start page](assets/screenshots/start.png) | ![The Models page](assets/screenshots/models.png) |

The real app against its scripted engine, drawn by `node assets/screenshots/src/capture.mjs`.

## Get started

1. Download `Keyhole-VERSION-windows-x64.zip` from the release (48 MB) and unpack it anywhere.
2. Double-click `Keyhole.exe`. Nothing is installed: it carries its own Node.js and the engine.
3. On **Models**, download a file. For Qwen4-35B-A3B, UD-IQ4_XS is the fastest (32 GB); Flash-Next's
   file is 102 GB. A download can be paused, resumed or cancelled, and is checked by SHA-256.
4. On **Start**, pick the file and its mode, choose the folder the model works in, and press
   **Start**. RAM, VRAM and context are set from this PC at the first run. The chat opens when the
   model has loaded, in about 20 to 35 seconds.

You need Windows 11, an AMD GPU with 16 GB, 32 GB of RAM and an NVMe SSD (the only setup tried so
far), and room for the model. Building from source, step by step: [docs/setup.md](docs/setup.md).
The app's guide: [docs/app.md](docs/app.md).

## The models

| Model | Files | Writes (reference PC) |
|---|---|---|
| **Qwen4-35B-A3B** | unsloth's UD-IQ4_XS, UD-Q4_K_M, UD-Q4_K_XL, UD-Q5_K_M, UD-Q5_K_XL, UD-Q6_K_XL (32 to 52 GB); the 8-bit Q8_0 (60 GB); a 4-bit-experts file made from it | 104 to 135 tok/s by file on one 600-token reply, exact, every expert in VRAM or RAM ([docs/quants.md](docs/quants.md)) |
| **Qwen4-35B-A3B-Uncensored** | an 8-bit download, and a 4-bit-experts file made from it | 138 to 140 tok/s, exact ([docs/qwen4-35b.md](docs/qwen4-35b.md)) |
| **Qwen3.8-Flash-Next** | IQ4_NL (102 GB), with its drafting head and vision file | 70 tok/s by default, 37 exact ([results/vs-llamacpp.md](results/vs-llamacpp.md)) |

Each model has **Exact** mode: the file's own output, the same on every run. Flash-Next's default,
**Never waiting**, trades a little closeness to exact for speed: the same most likely token at 233 to
244 of 249 positions. Every mode, with what it gives and gives up: [docs/modes.md](docs/modes.md).

## Use it from

- **The Keyhole app**: chat with the model while it reads, writes and runs things in your folder,
  with each step shown, commands asked first, and a live preview of what it builds.
- **Claude Code**: `bash code.sh qwen4-35b-iq4xs` from the folder to work in (or the app's "Open in
  Claude Code").
- **Any OpenAI or Anthropic client**: `bash serve.sh qwen4-35b-iq4xs` serves both APIs at
  `http://127.0.0.1:8080/v1`, with streaming, tool calls and pictures.
- **A terminal chat**: `bash chat.sh qwen4-35b-iq4xs`.

## Honest limits

- Tested on one PC, under Windows, on one AMD card. Other GPUs and Linux are untried.
- One request at a time.
- A long context costs speed as it fills: Flash-Next went from 40 tok/s to 24 to 29 near 131,072
  tokens held. Past 131,072, Qwen4-35B-A3B holds its keys in 16 bits, which moves exact output a
  little.
- No task has yet measured which file or mode answers better: the distances are measured, the
  answers are not.

The full list: [docs/limits.md](docs/limits.md). What was tried and did not pay, with numbers:
[docs/negative-results.md](docs/negative-results.md).

## Learn more

| | |
|---|---|
| [docs/architecture.md](docs/architecture.md) | how a token is computed, file by file |
| [docs/benchmarks.md](docs/benchmarks.md) | every number of record, with its command |
| [results/now.md](results/now.md) | where things stand today |
| [docs/modes.md](docs/modes.md) | the modes and what each costs |
| [docs/quants.md](docs/quants.md) | unsloth's files of Qwen4-35B-A3B: how close and how fast |
| [docs/setup.md](docs/setup.md), [docs/app.md](docs/app.md) | building, setup, and the app |
| [docs/README.md](docs/README.md) | every page of the documentation |
| [AGENTS.md](AGENTS.md), [CONTRIBUTING.md](CONTRIBUTING.md) | the map of the repository, the rules and the gates |

## Support

Keyhole is built in the open by one person. If it runs your models faster, you can support its work:
[buymeacoffee.com/itroy0](https://buymeacoffee.com/itroy0).

## License and credits

Apache License 2.0: see `LICENSE` and `NOTICE`. The models have licenses of their own (`NOTICE`).

Keyhole is by iTroy0. It stands on the work of many others: the models and their makers, llama.cpp
and ggml, wgpu and Rust, and the research it learned from. [CREDITS.md](CREDITS.md) names them,
with what was taken from each. Thanks to Anthropic, whose models Claude Fable 5.2 and Claude Opus
5.5 made this project possible.
