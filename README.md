<div align="center">
<picture>
  <source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="docs/assets/still/hero-banner-dark.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/still/hero-banner-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-banner-dark.svg">
  <img width="100%" src="docs/assets/hero-banner-light.svg" alt="Keyhole — local MoE inference beyond VRAM">
</picture>

**Keyhole runs large mixture-of-experts models on one PC by splitting work between your GPU and CPU.**

<a href="https://github.com/iTroy0/Keyhole/blob/main/LICENSE"><img src="docs/assets/brand/license.svg" alt="Apache 2.0"></a>
<a href="https://github.com/iTroy0/Keyhole/blob/a3f86338025887881d19989d14f6abf450fd01c6/engine/Cargo.toml"><img src="docs/assets/brand/rust.svg" alt="Rust 2021 edition"></a>
<a href="#quick-start"><img src="docs/assets/brand/platform.svg" alt="Windows 11 and Linux preview"></a>
<a href="https://github.com/iTroy0/Keyhole/releases/tag/v0.1.20"><img src="docs/assets/brand/release.svg" alt="Release v0.1.20"></a>

[**Download**](https://github.com/iTroy0/Keyhole/releases/latest) · [Quick start](#quick-start) · [Benchmarks](#benchmarks) · [Architecture](#architecture) · [Documentation](https://github.com/iTroy0/Keyhole/tree/main/docs)

</div>

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/still/runtime-showcase.svg">
  <img width="100%" src="docs/assets/runtime-showcase.svg" alt="Recorded Qwen4-35B-A3B UD-IQ4_XS run: 6,471 experts in VRAM and 3,769 in RAM. A 1,354-token prompt at 926.74 tok/s followed by 3,000 code tokens at 274.42 tok/s.">
</picture>

*Timed replay of [two upstream runs](https://github.com/iTroy0/Keyhole/blob/a3f86338025887881d19989d14f6abf450fd01c6/results/vs-llamacpp.md) on a 16 GB Radeon RX 7900 GRE. The readout switches between recorded averages (274.42 and 274.19 tok/s), not instantaneous samples.*

**Fork preview.** This is [Sharkjpg’s RDNA4 / AVX2 fork](https://github.com/Sharkjpg/KeyholeAVX2/blob/2611fc1eb1b7ce60f6a556fca3f5d7ec08bbb1ab/README.md#about-this-fork). The instructions and results below describe [iTroy0/Keyhole](https://github.com/iTroy0/Keyhole), not a separate fork release.

## Quick start

**Windows 11:** Unpack the [Windows x64 release](https://github.com/iTroy0/Keyhole/releases/latest) and launch `Keyhole.exe`. In **Models**, download **Qwen4-35B-A3B UD-IQ4_XS** (32 GB). On **Start**, choose the model, mode and working folder, then press **Start** to chat.

**Linux x64 (preview):** Unpack the Linux release in your home directory. In the extracted folder, run `./Keyhole` for the desktop app or use the commands below for a local server. You need a Vulkan driver and loader. The desktop app also needs WebKitGTK 4.1. See [Linux setup and locked-memory limits](https://github.com/iTroy0/Keyhole/blob/a3f86338025887881d19989d14f6abf450fd01c6/docs/linux-app.md).

```bash
./keyhole-cli list
./keyhole-cli pull Qwen4-35B-A3B-UD-IQ4_XS
./keyhole-cli serve qwen4-35b-iq4xs --port 8099
```

Point a chat-completions client at `http://127.0.0.1:8099/v1`. The download uses the file name; the server uses the shorter mode name.

<details>
<summary><strong>Build the upstream engine on Linux</strong></summary>

Use Git, Rust 1.94 or newer and Node.js 18.17 or newer. This builds the engine for the CLI, not the desktop window.

```bash
git clone --branch main https://github.com/iTroy0/Keyhole.git
cd Keyhole
cargo build --locked --release --manifest-path engine/Cargo.toml
./keyhole-cli list
```

Run the `pull` and `serve` commands above from the repository root. For Windows builds, see [source setup](https://github.com/iTroy0/Keyhole/blob/a3f86338025887881d19989d14f6abf450fd01c6/docs/setup.md).

</details>

<details>
<summary><strong>Change the context, RAM budget or port</strong></summary>

```bash
./keyhole-cli serve qwen4-35b-iq4xs --ctx 32768 --ram-gb 16 --port 8099
```

- `--ctx` sets the context length in tokens. Longer contexts leave less VRAM for experts.
- `--ram-gb` budgets host memory for experts, not total process memory. Leave room for the OS and parked chats.
- `--port` selects the listening port. Keep the default loopback binding for local clients.

See the [CLI implementation](https://github.com/iTroy0/Keyhole/blob/a3f86338025887881d19989d14f6abf450fd01c6/app/cli.mjs) and [model modes](https://github.com/iTroy0/Keyhole/blob/a3f86338025887881d19989d14f6abf450fd01c6/docs/modes.md) before changing presets.

</details>

## What fits on one PC?

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/still/features-bento.svg">
  <img width="100%" src="docs/assets/features-bento.svg" alt="Keyhole can split experts across GPU and CPU, use Vulkan on tested Radeon and GeForce hardware, park conversations in RAM and check MTP drafts.">
</picture>

**Qwen4-35B-A3B** picks eight of 256 routed experts per layer for each token. On the reference PC, the 4-bit and 5-bit files fit across VRAM and RAM. Once loaded, those runs don’t need to fetch experts from disk.

**Qwen3.8-Flash-Next** uses a third tier. Its 102 GB 4-bit file leaves some experts on the SSD. Choose **Exact** for the file’s own output. The default **Never waiting** mode can change tokens rather than stall on storage. [Compare modes](https://github.com/iTroy0/Keyhole/blob/a3f86338025887881d19989d14f6abf450fd01c6/docs/modes.md).

These are the two supported families, not a general GGUF loader for arbitrary architectures. Check the [model guide](https://github.com/iTroy0/Keyhole/blob/a3f86338025887881d19989d14f6abf450fd01c6/docs/custom-models.md) and [hardware limits](https://github.com/iTroy0/Keyhole/blob/a3f86338025887881d19989d14f6abf450fd01c6/docs/limits.md). Upstream also reports runs on [RX 9070 XT](https://github.com/iTroy0/Keyhole/blob/a3f86338025887881d19989d14f6abf450fd01c6/results/rx9070xt.md) and [RTX 3090](https://github.com/iTroy0/Keyhole/blob/a3f86338025887881d19989d14f6abf450fd01c6/results/rtx3090.md) hardware.

## Benchmarks

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/still/benchmarks-animated.svg">
  <img width="100%" src="docs/assets/benchmarks-animated.svg" alt="On the same Qwen4-35B-A3B code prompt, Keyhole generated 111.82 tok/s without the drafting head and 251.20 tok/s with it.">
</picture>

**2.25× on this code reply.** In [upstream’s December 11 comparison](https://github.com/iTroy0/Keyhole/blob/a3f86338025887881d19989d14f6abf450fd01c6/results/qwen4-35b.md#L2836-L2850), both runs generated 3,000 tokens. With the drafting head, the main model kept 2,289 of 2,796 proposals. The head also took VRAM: 6,381 experts fit with it, versus 6,880 without it.

<details>
<summary><strong>Decode across four quantizations · December 18</strong></summary>

The same PC ran four Qwen4-35B-A3B files on **December 18, 2026**, using **Keyhole 0.1.19**. The release badge links to 0.1.20; these measurements are from the earlier binary.

![Code generation in tok/s: UD-IQ4_XS 274.42, UD-Q4_K_XL 260.51, UD-Q5_K_M 225.73, UD-Q6_K_XL 195.54.](docs/assets/benchmarks-decode.svg)

The chart shows the faster of two greedy code replies per file with a Q4_0 drafting head. These rates include accepted draft tokens. They don’t predict the speed of a sampled chat.

</details>

<details>
<summary><strong>Long prompt: processing 100,000 input tokens</strong></summary>

![Prefill in tok/s: UD-IQ4_XS 1545.37, UD-Q4_K_XL 1437.56, UD-Q5_K_M 1338.73, UD-Q6_K_XL 1323.41.](docs/assets/benchmarks-prefill.svg)

Each file ran once at a context of 131,072. This measures reading the prompt, not generating a reply.

</details>

[Both runs and commands](https://github.com/iTroy0/Keyhole/blob/a3f86338025887881d19989d14f6abf450fd01c6/results/vs-llamacpp.md) · [Expert counts](https://github.com/iTroy0/Keyhole/blob/a3f86338025887881d19989d14f6abf450fd01c6/results/now.md) · [Reference PC](https://github.com/iTroy0/Keyhole/blob/a3f86338025887881d19989d14f6abf450fd01c6/results/rig.json)

## Architecture

The diagram shows the in-memory path after loading. Expert placement depends on the file and memory budget. In the December 11 drafting run, 0.1% of picks still came from the drive.

<picture>
  <source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="docs/assets/still/architecture-animated.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/still/architecture-animated-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-animated.svg">
  <img width="100%" src="docs/assets/architecture-animated-light.svg" alt="Rust loads GGUF weights. The GPU runs VRAM experts while the CPU computes RAM experts. A Vulkan event synchronizes their results before the next layer.">
</picture>

The Rust host schedules WGSL kernels through wgpu’s Vulkan backend. Instead of copying each selected expert to the GPU, the CPU computes its contribution in place with AVX2 or AVX-512 and returns the sum.

**Multi-token prediction (MTP)** lets a drafting head propose a sequence for the main model to verify. **Conversation parking** (`KEYHOLE_PARK`) saves inactive state, including the KV cache, in RAM so a returning chat can resume without rereading the whole prompt.

[Execution details](https://github.com/iTroy0/Keyhole/blob/a3f86338025887881d19989d14f6abf450fd01c6/docs/architecture.md) · [Draft verification](https://github.com/iTroy0/Keyhole/blob/a3f86338025887881d19989d14f6abf450fd01c6/docs/qwen4-mtp.md) · [Parking implementation](https://github.com/iTroy0/Keyhole/blob/a3f86338025887881d19989d14f6abf450fd01c6/engine/src/server/park.rs)

## Project

Keyhole is by **iTroy0**. [Contribute](https://github.com/iTroy0/Keyhole/blob/main/CONTRIBUTING.md) · [Report an issue](https://github.com/iTroy0/Keyhole/issues) · [Contributors](https://github.com/iTroy0/Keyhole/graphs/contributors) · [Credits](https://github.com/iTroy0/Keyhole/blob/main/CREDITS.md) · [Support the author](https://buymeacoffee.com/itroy0)

[Apache 2.0](https://github.com/iTroy0/Keyhole/blob/main/LICENSE). Model licenses are separate; see [NOTICE](https://github.com/iTroy0/Keyhole/blob/main/NOTICE). [Brand and launch assets](docs/marketing/BRAND.md).