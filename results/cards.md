# Other cards and PCs, and Linux

What ran on other cards and PCs, on Linux, and on a processor without AVX-512. Their speeds, every run that was sent: [benchmarks.md](benchmarks.md#other-pcs).

## What holds now

Where a section further down says otherwise, this list is the later word. What was replaced or did not pay is in the [history](archive/cards-history.md).

- The RX 9000 cards' threads hold a matrix's numbers in another order than the RX 7000's. Faster reading (`KEYHOLE_READ16=1`) takes the order the card has, and reads exactly where it knows neither ([the orders, by chip](#where-a-cards-threads-hold-a-matrix-by-chip-2026-12-29)).
- Muse Glimmer's replies in 16 bits have kernels for the RX 9000's order as well, right in an emulator ([there](#muse-glimmers-written-runs-in-16-bits-as-an-rx-9000-card-runs-them-2027-01-01)) and on an RX 9070 XT under Linux, where they write 46 to 68% faster than exactly ([there](#muse-glimmer-and-the-newer-16-bit-reads-on-an-rx-9070-xt-under-linux-2027-01-01)).
- RDNA4 (RX 9000) under Windows: AMD's drivers up to 32.0.32029.2010 (Adrenalin 26.11.2) give some of a kernel's own arrays and vectors places in other threads' memory, so the engine probes for that at the load and writes the loops that fill them out ([what the driver does](#what-the-driver-does-wrong-on-the-rx-9000-cards-2026-12-29)). 32.0.32031.5009 (26.12.1) does not. The card reads long prompts as RDNA3 does since 2026-12-23 ([its default](reading.md#short-pieces-in-the-experts-form-and-long-pieces-in-f32-2026-12-22)).
- The RX 7600, the Radeon 740M to 890M and the RX 5000 and RX 6000 cards have two thirds of the RX 7900 GRE's registers. By AMD's compiler a written run's delta rule ran out of them there; on Windows such a card now takes it in a form that fits, with the same bits ([the count](#the-engines-kernels-on-other-radeon-chips-by-amds-compiler-2026-12-24), [the form](#the-delta-rule-for-chips-with-fewer-registers-2026-12-24)). Not measured on such a card.
- RDNA2 (an RX 6950 XT) takes about twice the RX 7900 GRE's time on the same kernels: its chip does half the 32-bit arithmetic a second ([there](#an-rx-6950-xt-rdna2-half-the-arithmetic-and-one-kernel-out-of-registers-2026-12-27)).
- NemoChonk-Nano on cards that are not here: no kernel of its three measured files runs out of registers on the smaller chips, none needs what an RX 9070 XT's driver computes wrong, and as on cards of 8, 10 and 12 GB its 2- and 3-bit files load at 131,072 positions ([there](#nemochonk-nano-on-cards-that-are-not-here-2026-12-26)). Not run on such a card.
- Muse Glimmer on cards that are not here: its kernels gave the RX 7900 GRE's bits as two of AMD's drivers build them for an RX 9070, in an emulator, and none runs out of registers on chips from the RX 6600 to the RX 9070 XT ([there](glimmer.md#on-radeon-cards-that-are-not-here)). An RX 9070 XT under Linux has given the exact gates' hashes since ([there](#muse-glimmer-and-the-newer-16-bit-reads-on-an-rx-9070-xt-under-linux-2027-01-01)).
- On Linux NemoChonk-Nano's load read the card's budget before Mesa's driver counted the memory of the load's own trial as free, and left over half of the card empty. It waits for that now, some 0.2 s: 5,383 experts in VRAM for 1,022, and 177.1 tok/s written for 82.5 ([there](#nemochonk-nano-on-linux-a-budget-read-too-soon-an-rx-7900-gre-2026-12-27)).
- NVIDIA's cards take their matrix units where the load's own check gives every output the CPU's bits: an RTX 3070 Laptop GPU read 8,192 tokens at 549.53 and 550.67 tok/s for 391.90 ([there](#a-long-pieces-products-on-nvidias-matrix-units-the-same-arithmetic-in-products-of-16-x-16-x-32-2026-12-18)). An RTX 3090 wrote UD-IQ4_XS at 245.5 and 249.2 ([there](#what-it-measured)).
- Without AVX-512 the CPU takes AVX2 kernels with the same bits, 3 to 5% slower where forced on the reference PC ([AVX2](archive/cards-history.md#the-cpus-kernels-with-avx2-the-same-bits-3-to-5-slower-on-the-reference-pc)); a Ryzen 9 5900X runs on them.
- AMD's cards before RDNA (Vega and older) read results that the card had not finished writing: Qwen4-35B-A3B wrote its words twice and NemoChonk-Nano ended in a panic on a Vega Frontier Edition. Their driver is told to wait for the kernels since 0.1.31, and on that card both models write as they should since. One of its two tunes of NemoChonk-Nano met other numbers in a second run, so something rarer may be left ([there](#cards-before-rdna-a-hand-off-that-did-not-wait-2026-12-29)).
- On Linux a card that fills up during a pass can hang and reset the GPU; keeping it from filling makes that rarer, not impossible ([what is left](#what-this-does-not-do)).

## Where a prompt's time goes, and what could halve it

### A long piece's products on NVIDIA's matrix units: the same arithmetic in products of 16 x 16 x 32 (2026-12-18)

The matrix units' kernels of 2026-12-09 were written for AMD's units: int8 products of 16 × 16 × 16, in subgroups of 64
threads each holding 4 of a 16 × 16 matrix of 32-bit numbers. NVIDIA's cards list int8 products of 16 × 16 × 32 and 16 ×
8 × 32 alone (an RTX 3090's list: `results/cache/rtx3090/first-test/05-units.txt`), in subgroups of 32 holding 8, so the
engine left their units off. `kbench mma wide` had measured 305.5 T int8 multiply-adds a second on an RTX 3090 and 153.6 T
on an RTX 3070 Laptop GPU ([cards.md](#an-rtx-3090)) with a kernel that kept one component of each product: the driver
computes only the half of a product that component is in, and with every component kept the laptop's units measure 76.1 T
(below), what 40 SMs of 1,024 int8 multiply-adds a clock give at 1.9 GHz; NVIDIA gives the 3090 284 int8 TOPS, 142 T
multiply-adds a second. This PC's RX 7900 GRE measures 47.5 T, near the 46 T of AMD's 91.96 TOPS at 2,245 MHz. Over a
block's four limb products the laptop's units compute 19 T of a product's multiply-adds, twice its 9.0 T of f32 fused
multiply-adds (`kbench card`). This section writes the same kernels for NVIDIA's units, with the same arithmetic, so that
each output has the bits AMD's units give; checks them on this PC in NVIDIA's arrangement and on an RTX 3070 Laptop GPU;
and takes them by default on NVIDIA's cards where the load's own check of them passes.

**In short:**
- **The kernels** (`engine/src/mma.rs`, `mma::Units`): a block of 32 weights is one product of 16 × 16 × 32 a limb where
  AMD's units take two of 16 × 16 × 16, the same int32 sums. They multiply int8 by int8 alone, which every list of NVIDIA's
  has (an RTX 3070 Laptop GPU's driver lists no int8 by uint8): the low limbs are taken less 128, and each row's sum of
  the block's integers Σq puts back what that takes, (2^8 128 + 128) Σq and 128 Σq, so the int32 sums are AMD's. Q6_K's scales are of 16 weights: each half of a block is a
  product of its own, over the half's 16 weights and 16 zeros (its rows of weights in workgroup memory 64 bytes apart,
  the zeros written once), which gives each half's sum as AMD's two steps of 16 give it. A component's row and column
  come from a matrix of 16 r + c loaded into the accumulators' type, as on AMD, so no layout of NVIDIA's is assumed; a
  thread holds 8 components, a workgroup has a subgroup for each place of tiles (128 to 512 threads), and each tile's
  sums go into its outputs as soon as they are made, an output's operations and their order unchanged. `mma::as_written`
  finds the units by a probe of their own (an int8 product of 16 × 16 × 32, the components a thread holds) and keeps
  them off where a driver refuses it.
- **The units' own check at the load**: where a device's units are not AMD's, one product of every kind (each packing, a
  run's positions and the experts by expert, in the shapes taken) is held against the CPU's arithmetic at every output
  before the units are taken; on any other bits they stay off and the load says why (`mma::check`). 13 ms on this card
  with NVIDIA's arrangement and 17 ms on an RTX 3070 Laptop GPU once its kernels are in the driver's cache (2.6 to 3.7 s
  on the laptop the first time).
- **AMD's kernels did not move**: the words of 4,205 kernels of every kind, packing, shape and size AMD's units take, and
  of the engine's markers, hash as the code before wrote them (the test `mma::tests::amd_words_as_before`), and the six
  files' 46-token gates print their hashes.
- **The same bits as the CPU's**: `kbench mma exact` holds every output of every kind of the units' kernel against the
  arithmetic done on the CPU (`engine/src/mma/check.rs`): on this card 192 of 192 kernels, AMD's and NVIDIA's
  arrangement of them (`mma::WIDE_ON_AMD`: two products of 16 × 16 × 16 for each of 16 × 16 × 32), every output the CPU's
  to the bit, in GLSL's memory model and in Vulkan's; on the RTX 3070 Laptop GPU 102 of 102. NVIDIA's arrangement in the
  engine gives the 46-token gates' hashes of AMD's.
- **On an RTX 3070 Laptop GPU** (below): a text of 8,192 tokens read at 549.53 and 550.67 tok/s with the units, for 391.90
  without them; 4,096 tokens read four times with the units, every layer's hashes the same where VRAM's experts are
  pinned. The reads without the units lost time to slow layers, all four of them; none of the eight with the units did.
- **NVIDIA's defaults** (`mma::WIDE_BY_DEFAULT`): the units taken wherever the load's check passes (`KEYHOLE_MMA=0`:
  never), a run's products from 512 positions on in workgroups of 64 rows by 64 positions, and the experts by expert,
  UD-IQ4_XS's too, in pieces from 1,024 on in 128 by 32; Flash-Next's words keep them off, as on AMD's cards.
- **Switches**: `KEYHOLE_MMA_SHAPE` and `KEYHOLE_MMA_MANY` (rows and positions a workgroup, tiles a subgroup along each:
  `128,64,2,2`) for the dense products and the experts by expert, on any card; `KEYHOLE_MMA=all` puts UD-IQ4_XS's experts
  by expert on the units too (NVIDIA's units do so unless `KEYHOLE_MMA=dense`, `mma::WIDE_OVER_ROWS`);
  `KEYHOLE_MMA_MODEL=vulkan` writes NVIDIA's kernels in Vulkan's memory model; `KEYHOLE_MMA_UNITS=wide` takes NVIDIA's
  arrangement on AMD's units, to check it; `KEYHOLE_MMA_MANY_FROM=N` puts the experts by expert on the units in pieces of N
  positions or more (1,024 on NVIDIA's units, `KEYHOLE_MMA_FROM`'s 512 on AMD's).

#### The words of AMD's kernels

`cargo test --release --offline --manifest-path engine/Cargo.toml --lib mma::tests`: the test hashes the words of the probe,
`limbs` (12), `rate` (4), `rate_int8` (3), `q8` (81) and of `product` for every packing, a run's positions (two ways of
placing the outputs) and the experts by expert (two places in the expert), with and without the limbs made ahead, in nine
shapes and nine sizes (3,888), and of 216 markers the engine's load makes (`from_marker`): 4,205 kernels in 30 groups,
each group's hash that of the code at 9720e35e. So the engine runs the same kernels on this card, and no AMD speed run was
needed. `cargo test`: every line 0 failed, the library's 271 passed and 1 ignored with the two new tests. The gates as of record (`verify ... --vram-gb 9
--still`): UD-IQ4_XS `ccedd55e2892fec9`, UD-Q4_K_M `60a33d67c58763ac`, UD-Q5_K_M `bca5f6ec7b18dfa3`, UD-Q4_K_XL
`381635b3faf68f69`, UD-Q5_K_XL `5cf04e8ebdc5db2d`, UD-Q6_K_XL `0327825f23a1ce3d`, all 1,840 picks each.

#### Every kind against the CPU

`kbench mma exact` makes random weights of each packing with sane scales, packed as the engine packs them, and inputs
spread as a layer's (a scale of 2^-6 to 2^6 a position, one number in 64 thirty times larger, one block in 16 all zero);
then for each packing a run of 150 positions over 1,040 rows of 2,048 (the last tiles of rows and of positions cut), in five
shapes and into a wider row, the limbs made ahead where the shape allows it, and three experts of 37, 70 and 5 pairs by
expert over 512 rows of 2,048 and 2,048 rows of 512 in three shapes; every output against the CPU's. On the RX 7900 GRE
(two runs, `KEYHOLE_MMA_MODEL` unset and `vulkan`): `192 of 192 kernels gave every output the CPU's`, AMD's arrangement
and NVIDIA's on AMD's units, with workgroups of 128, 256 and 512 threads. The CPU's arithmetic is that of the section of
2026-12-09: so a card whose units agree with it agrees with this one.

The 46-token gates with every product on the units (`KEYHOLE_MMA_FROM=9`, `--batch 46 --long 1`, `--vram-gb 9 --still`),
AMD's arrangement against NVIDIA's on AMD's units (`KEYHOLE_MMA_UNITS=wide`, also with `KEYHOLE_MMA_SHAPE=128,64,2,2
KEYHOLE_MMA_MANY=64,32,2,2` and with `KEYHOLE_MMA_MODEL=vulkan`): UD-IQ4_XS `4bfc8bdcc1a1ae7e` (of record; its experts by
expert on the row kernel), with them on the units too (`KEYHOLE_MMA=all`) `86977eee325d3eba` in each arrangement and
shape; UD-Q4_K_M `70767f1bb25a9f1b` and UD-Q5_K_M `354251452ab99502` (of record) in both; all 1,840 picks and the KL of
record each time.

#### The units' own check at the load

`mma::as_written` (in `Gpu::new`) takes units other than AMD's only once `mma::check::run` has passed: twelve products, each
packing a run's positions in the dense shape and the experts by expert (two experts, a column and part of one, and five
pairs) in the experts' shape, over two tiles of rows of 256 inputs the last cut short, random weights with sane scales and
one f16 scale below its normal range, inputs spread as a layer's; every output against the CPU's, the kernels compiled
several at a time and run in one submission. On the RX 7900 GRE with NVIDIA's arrangement (`KEYHOLE_MMA_UNITS=wide`, `kbench
mma probe`): `12 kinds of product, every output the CPU's`, 13, 13 and 14 ms in three runs, 131 ms with shapes whose kernels
the driver had not compiled before, the same in Vulkan's memory model; on AMD's own arrangement (`KEYHOLE_MMA_CHECK=1`) 142
ms the first time. With one input changed after the CPU's product was made (`KEYHOLE_MMA_CHECK=corrupt`): `Q8, a run's
positions, in 64,64,2,2 gave 80 of 5520 outputs other than the CPU's ...: they stay off`, and `kbench mma probe` says the
units are not enabled. AMD's units are not checked unless asked (their kernels' words are as before and checked here).
The f16 scale below its normal range passes on this card: its units take such a scale as the CPU does.

#### What an RTX 3070 Laptop GPU's driver lists, and int8 by int8 alone

The test's first run on an RTX 3070 Laptop GPU (driver 616.92, 2026-12-18) stopped at its probe: that driver lists int8
products of 16 × 16 × 32 and 16 × 8 × 32 only as int8 by int8 into int32 and uint8 by uint8 into uint32, where an RTX
3090's lists int8 by uint8 too (`results/cache/rtx3090/first-test/05-units.txt`), and the kernels then multiplied each
low limb, a byte of 0 to 255, as uint8. So the units were not offered, and the probe said only that they were not
enabled. Now NVIDIA's arrangement takes every limb as a signed byte, l0, l1 and l2 less 128 (their top bit turned), and
each row adds back per block what that takes from its two int32 sums: 2^8 s1 + s0 lacks (2^8 128 + 128) Σq = 32,896 Σq and
2^8 s3 + s2 lacks 128 Σq, Σq the row's integers' sum over the block (each half's, for Q6_K), made while its weights are
staged (a subgroup's threads of the row's words summed in a cluster). The sums are AMD's to the bit before they are
made f32. One arrangement serves every NVIDIA list. When the units are not taken the probe and the load say why (`mma::refused`).

On the RX 7900 GRE with NVIDIA's arrangement forced (`mma::WIDE_ON_AMD`, AMD's units offer int8 by int8 too): `kbench mma
exact` 192 of 192 kernels every output the CPU's (AMD's own arrangement and this one), in GLSL's and Vulkan's memory model;
with `KEYHOLE_MMA_UNITS=wide` the engine's 46-token gates with every product on the units print AMD's hashes (UD-IQ4_XS
`86977eee325d3eba` with its experts on the units, UD-Q4_K_M `70767f1bb25a9f1b`, UD-Q5_K_M `354251452ab99502` in Vulkan's
model), and the test's own gates (`34286109e22fc77f`, `9f24dfccda66138d`, `fb625e3b9c85290b`) with every line of their
traces. AMD's own kernels' words are as before.

The same run measured the units' int8 rate (`kbench mma wide`, the clock at 1,890 MHz): 151.1 T multiply-adds a second
with chains of a B each and 153.4 T with chains alike, both a component of each kept. So the chains were not computed as
one, and both are still twice the 77 T that 40 SMs of 1,024 int8 multiply-adds a clock give at 1,890 MHz. A thread kept one
component of each chain's 16 × 16 sum, and a driver that computes such a product as two of 16 × 8 may leave out the half
nobody reads; `kbench mma wide` now also measures chains of a B each with every component kept, and A and B loaded anew each
round from places that vary with it (`mma::rate_int8_whole`), all four side by side. On the RX 7900 GRE: 47.8, 48.4, 48.7
and 45.8 T. Which of NVIDIA's holds is the test's to show. Its memory's watch (`kbench watch`) had stopped at its start on
that PC, a counter of Windows' missing there; it now reads the counters the PC has, as the engine's watch does.

#### The RTX 3070 Laptop GPU's second run: exact, and a long read 40% faster

The test's second run on the RTX 3070 Laptop GPU (2026-12-18, `results/cache/rtx3070-laptop/int8-2`, every step ended):

- **The units taken and exact.** The probe found subgroups of 32 holding 8 components (thread t's first (16 r + c):
  0, 1, 8, 9, 128, 129, 136, 137), the load's own check passed its 12 kinds and refused the units with one input changed,
  and `kbench mma exact` gave 102 of 102 kernels every output the CPU's.
- **The rate.** `kbench mma wide`: 153.5 T with eight chains alike and 152.4 T with a B each, a component of each kept;
  76.1 T with a B each and every component kept, and 76.1 T with A and B loaded anew each round. So with one component
  kept the driver computes half of each product, and the units' rate is 76 T, what 40 SMs of 1,024 int8 multiply-adds a
  clock give at 1.9 GHz.
- **The 46-token gates** (`--vram-gb 3 --ram-gb 6 --still --batch 46 --long 1`): all 1,840 picks the reference's and a KL of
  -1.0e-9 in all three, h′ within 1.4e-6, 1.8e-6 and 1.9e-6 of the lab's 32-bit reference (this PC: 2.5e-6, 2.1e-6, 2.2e-6).
  The hashes are not this PC's (without the units `0837812795a3ad78` for `34286109e22fc77f`): the traces part from the first
  layer on, the experts in the same places, in every run, the units' or not. So NVIDIA's other kernels already round
  otherwise (an `exp` or a root is the driver's own); the units' kernels gave the CPU's bits in every kind (`exact`).
- **A text of 8,192 tokens read at once** (the app's settings, the card's own read shapes, A B B A): 391.90 tok/s without
  the units, 549.53 and 550.67 with them, 171.05 without them again. A layer up to its picks on the GPU's clock 61.4, 42.2,
  42.3 and 87.4 ms; the experts by expert 1.51, 1.12, 1.12 and 6.68 us a pair. The last run lost seconds in bursts: some
  layers took 0.26 to 1.22 s where they take 0.05 (up to their picks) and 0.25 to 0.50 s where they take 0.015 (the experts),
  the card 100% busy at 1,650 to 1,860 MHz meanwhile, as the RTX 3090 did (results/cards.md, "Not explained"). The first
  run without the units had a shorter burst (layers at 0.24 to 0.27 s, its last at 0.86); the runs with them had none. The
  card held 7.00 to 7.02 GB through the runs without the units and 6.72 to 6.79 with them (Windows' counters; its budget
  7.60). Not settled; the card near full, Windows moving some of its memory to RAM, would fit.
- **The products alone** (`kbench mma read`, the units in 64 × 64, 2 × 2 and 128 × 32, 2 × 2), us a position of a layer's
  fixed products by piece of 150, 512, 1,024 and 2,048: the read's kernels 24.4, 22.9, 22.5 and 22.3, the units 32.6, 19.2,
  17.1 and 17.0; the experts by expert, us a pair: 2.61, 1.71, 1.55 and 1.45 against 6.50, 1.93, 1.36 and 1.18. So the
  units' products run at 2.3 to 3.5 T of their multiply-adds, where the units' 76 T give 19 over a block's four limb
  products (below, "Where the units' time goes on NVIDIA's card"): below 512 positions they lose, and the experts by expert
  gain only from 1,024 on (`mma::many_from`: 1,024 on `WIDE` units, `from` on AMD's).
- **The load's check** took 2.6 to 3.7 s where its kernels were new to the driver for that program (the first probe, the
  Vulkan model's, new shapes in kbench, the engine's first load with them), and 15 to 18 ms on every load after: the driver
  keeps them. The engine's first load with new shapes took 24.4 s for 12.5 without the units, its own units' kernels made
  then as well.

#### Every read the same numbers, where the same experts are in VRAM

With the units, the two reads of the 8,192 tokens wrote the same first 24 of their 32 tokens, where the two without them
wrote the same 32. Their loads held 1,515 and 1,516 experts in VRAM, the two without the units 1,517 and 1,517: an expert
the CPU computes in one run and the GPU in another changes the last bits (`qwen4.rs`, "an expert the CPU computes in one run
and the GPU in another shows in the last bits"; the gates pin VRAM's experts for this). A load whose experts are not pinned
by `--vram-gb` holds what its VRAM has room for, which varies by an expert or two. On this card with NVIDIA's arrangement
forced (`KEYHOLE_MMA_UNITS=wide`, the 8,192 tokens, 8 written, `KEYHOLE_TRACE` for every layer's hashes): not pinned, three
loads held 6,459, 6,496 and 6,499 experts, and their traces part at layer 5, in the CPU's sum and the experts' places first;
pinned (`--vram-gb 9`), three loads with the units, every line of their 490 the same, as two without them, with the experts
moving (`--vram-gb 9`) and kept still (`--still`) alike. So the reads with the units are deterministic where the same experts
are in VRAM; the laptop's two counted one apart. A short check reads 4,096 tokens on such a card four
times with the units and twice without, VRAM pinned, and twice with the units not pinned, every layer's hashes compared,
then times the units' products with parts cut out (`kbench mma parts`). Rehearsed here forced: the four the same in every
line of 245, the two without the same, the two not pinned (6,495 and 6,494 experts) parting at layer 15 in the experts'
places first.

On the RTX 3070 Laptop GPU (2026-12-18, `results/cache/rtx3070-laptop/int8-check-1`; 4,096 tokens read at once and 4
written, `KEYHOLE_TRACE` for every layer's hashes, `--vram-gb 2.4` to pin VRAM's experts): with the units and VRAM's 1,408
experts pinned, four reads every line of their 245 the same, the read's logits hashing to `2d21a46ab7f5d091`, at 579.67,
576.34, 580.62 and 577.72 tok/s; without the units, pinned, two the same (`e88470614f0b27bb`), at 195.73 and 262.88 tok/s;
with the units, not pinned, two loads of 1,975 experts each, the same (`ee248a380592fdcc`), at 548.32 and 546.78 tok/s.
The load's check took 17 ms (the CPU's products 7, the kernels made 5, run and read 6). So on NVIDIA's card too the reads
with the units are deterministic where the same experts are in VRAM.

The two reads without the units were slow again. On the GPU's clock a layer up to its picks took 165.6 and 105.1 ms (the
read's averages) and the VRAM experts by expert 4.52 and 3.55 us a pair, where with the units, pinned, the layer took 42.1
to 42.5 and the experts 1.08 to 1.09, and where the second run's first read without the units took 61.4 and 1.51. The card was busy
throughout (100%), at a higher clock than with the units (1,785 and 1,695 MHz at the median, for 1,590 to 1,665; its
memory at 6,001 MHz for 5,501; 96 and 93 W for 84 to 88), and held 6.99 GB for 6.71 to 6.79 with the units (Windows'
counters of the whole card; the engine's budget 7.60). All four reads without the units on this laptop lost time so, the
first only in one burst; none of the eight with them did. Not explained.

#### Where the units' time goes on NVIDIA's card

`kbench mma parts MODEL 4` times the units' products of UD-IQ4_XS's tensors (random inputs) as the engine takes them, and
with a part of the kernel left out (`mma::cut`; the outputs are then wrong): the limbs made ahead by a kernel of their own
(`mma::limbs`); the epilogue cut, each output's int32 sums added as integers without their conversions, scales and f32
sums; the limbs cut, no input read and no limbs made; and both. On the RTX 3070 Laptop GPU (2026-12-18,
`results/cache/rtx3070-laptop/int8-check-1/10-parts.txt`, 64 × 64 with tiles of 2 × 2, the core at 1,545 MHz at the
median), us a position of a layer's fixed products by piece:

| | 150 | 512 | 1,024 | 2,048 |
|---|---|---|---|---|
| as the engine takes them | 32.524 | 18.915 | 16.457 | 16.425 |
| the limbs made ahead | 34.973 | 21.224 | 19.217 | 19.973 |
| the epilogue cut | 30.275 | 16.475 | 14.681 | 14.218 |
| the limbs cut | 19.658 | 11.421 | 10.156 | 9.906 |
| both cut | 14.957 | 8.000 | 7.008 | 6.586 |

At 2,048 positions the limbs take 40% of the time (6.519 of 16.425 us), the epilogue 13% (2.207), the two 60% (9.839):
with one cut, part of the other is hidden. Q5_K's 12,288 × 2,048, 43% of the products' multiply-adds, took 19.978 ms at
2,048 positions, 2.58 T of its multiply-adds where the units give 19: 13.136 ms without the limbs, 18.184 without the
epilogue, 8.531 without both (6.04 T). Its 2.06 × 10^11 int8 multiply-adds take the units 2.71 ms at 76.1 T: a seventh of
its time as taken, a third with both parts cut. The rest is the weights' staging into workgroup memory (each tile of 64
rows decoded again for each tile of 64 positions), the matrices' loads from there and the barriers between. An estimate
made before these timings put the epilogue first (NVIDIA's programming guide gives compute capability 8.6 16 conversions
of int32 to f32 a clock an SM, an eighth of its 128 f32 operations); it is the smaller part.

On this PC's RX 7900 GRE, in one sitting (`kbench mma read MODEL 3`, the same with `KEYHOLE_MMA_UNITS=wide`, then
`KEYHOLE_MMA_UNITS=wide kbench mma parts MODEL 4`), NVIDIA's arrangement took the fixed products at 8.066 us a position at
2,048 positions where AMD's own took 6.765 (8.498 and 7.049 at 1,024; the read's kernels 7.651 to 7.858); by parts at
2,048, 8.158 as taken, 6.979 without the limbs (14% less), 6.753 without the epilogue (17%), 5.616 without both (31%), and
9.138 with the limbs made ahead. There the limbs are the smaller part. The inputs that every tile of rows reads again,
16.8 MB at 2,048 positions, fit in that card's 64 MB Infinity Cache and not in the laptop's 4 MB L2, which would fit the
laptop's limbs costing some three times the share; not checked further.

What an exact way past them would take, estimated and not built:
- **The epilogue's** operations and their order are fixed by the bits: two int32 sums an output a block (four for Q6_K's
  two halves), each converted, combined and added in AMD's order. The 2^23 trick converts only values below 2^23, and the
  sums reach 2^27: by halves it takes more operations than the one conversion. Its 13% (27% for the Q6_K product) is the
  most there is to take, and no exact way to take it is known here.
- **The limbs** are made again by each of a product's tiles of rows: 192 times for Q5_K's 12,288 rows, which read 3.2 GB of
  inputs at 2,048 positions where the weights are 17 MB. Made once ahead they lose (19.973 us for 16.425): the limbs are
  four bytes a number, as many as the input, and every tile still copies them into workgroup memory. A workgroup that kept
  one tile of positions' limbs in workgroup memory and walked a band of tiles of rows, eight say, would make them once for
  the band, each output's operations and their order unchanged. Were the limbs' 40% cut to an eighth, the fixed products
  would take some 10.7 us a position at 2,048 for 16.4.
- **A shape for each product.** The shape search (`kbench mma shapes`, the second run's `07-shapes.txt`) found the largest
  products faster in workgroups of 128 rows (Q5_K's at 2,048 positions 15.930 ms in 128 × 64 with tiles of 4 × 2 for 19.899
  in 64 × 64; the Q8_0 products of 2,048 and 4,096 columns 8.056 and 4.240 ms in 128 × 128 for 10.782 and 5.602) and
  Q6_K's and the 260-row products slower there, so one shape for all is 64 × 64. Each product in its fastest shape, as the
  read's kernels have theirs (`KEYHOLE_READ_SHAPES`), would take some 19% off the fixed products at 2,048 positions and 16%
  at 1,024 (weighed by each product's time), the same bits in every shape (`kbench mma exact`).
- With the fixed products some 80% of a layer up to its picks (33.6 of 42.3 ms at 2,048), the shapes alone would take the
  layer to some 36 ms, and the read of 4,096 tokens at most some 8% faster: the two pieces' layers up to their picks are
  half of a pair's 173.8 ms on the GPU's clock, 28.4 ms of which pass between its experts by expert and the next layer.

#### NVIDIA's defaults

The engine takes NVIDIA's units without being asked (`mma::WIDE_BY_DEFAULT`), wherever the load's own check gives every
output the CPU's bits; `KEYHOLE_MMA=0` keeps them off, and Flash-Next's words keep them off as on AMD's cards. As the
laptop's numbers give:
- **The shapes**: a run's products in workgroups of 64 rows by 64 positions with tiles of 2 × 1 (`mma::WIDE_SHAPE`), the
  experts by expert in 128 by 32 with 2 × 2 (`mma::WIDE_MANY`). The laptop's search chose tiles of 2 × 2, with which the runs
  here were made; an RTX 3090's chose 2 × 1, which takes 0.4 to 1.7% longer on the laptop where 2 × 2 takes 20 to 23% longer
  on the 3090 ([cards.md](#the-shapes-on-two-cards), "The shapes, on two cards"). Both chose 128 × 32 with 2 × 2 for the experts.
- **From how many positions**: a run's products from 512 on (`KEYHOLE_MMA_FROM`), where the units took 19.2 us a position
  for the read's kernels' 22.9 (at 150, 32.6 for 24.4); the experts by expert from 1,024 on (`mma::WIDE_MANY_FROM`,
  `KEYHOLE_MMA_MANY_FROM`), 1.36 us a pair for 1.55 there, 1.93 for 1.71 at 512.
- **UD-IQ4_XS's experts by expert** on the units too (`mma::WIDE_OVER_ROWS`; on AMD's units they keep their row kernel):
  1.12 us a pair in the long read for the row kernel's 1.51, and 1.18 for 1.45 in pieces of 2,048 alone.

The laptop's reads of 549.53 and 550.67, and of 576.34 to 580.62 tok/s, ran with these, but with tiles of 2 × 2. The words of
AMD's kernels, and what AMD's units take, are as before.

#### On this card, against a read's kernels

`kbench mma read MODEL 3` and `kbench mma shapes MODEL 3` time the model's own long products (UD-IQ4_XS's tensors, the
inputs random) in pieces of 150, 512, 1,024 and 2,048 positions: the kernels a read takes without the units, in this card's
shapes, against the units' in this process's; the units' outputs held against the CPU's at six positions of every
product (every one the CPU's). On the RX 7900 GRE, us a position and layer of the fixed products and us a pair of the experts
by expert (gate, up and down):

| | 150 | 512 | 1,024 | 2,048 |
|---|---|---|---|---|
| fixed products, the read's kernels | 8.761 | 7.665 | 7.636 | 7.735 |
| fixed products, the units (64 × 64, 2 × 2) | 15.139 | 8.217 | 7.035 | 6.777 |
| experts by expert, the read's kernels (gate 8x4x4, down 8x4x8) | 1.136 | 0.610 | 0.554 | 0.542 |
| experts by expert, the units (128 × 32, 2 × 2) | 5.171 | 1.590 | 0.957 | 0.612 |

So on AMD's units a run's products gain from 1,024 positions and UD-IQ4_XS's experts by expert not at all, as the engine
takes them. The units' columns of 32 pairs are mostly empty in short pieces (a piece of 150 gives an expert some 5 pairs).
The shape search found 64 × 64 with tiles of 2 × 4 a little faster than the engine's 2 × 2 (6.769 and 6.416 us at 1,024 and
2,048 for 6.868 and 6.648, one run): not taken, AMD's words stay. Of the shapes within 3% of the fastest, the search takes
the one with the most workgroups where it has the fewest (a product's at 1,024 positions; for the experts by expert, by
their rows and columns a tile), so that a card of more SMs than the one measured is kept as busy: the shapes a laptop of 40
SMs finds are to serve NVIDIA's cards of 82 too.

#### The test on an NVIDIA card

A test pack (a folder and a zip; about 15 minutes) runs on an RTX 3070 Laptop GPU: the probe (in GLSL's memory
model and in Vulkan's, taking the first that runs), with the load's check; the units' int8 rate with chains of a B each
(`mma::rate_int8_apart`, 47.5 T here as with the chains alike); the check refusing the units with one input changed;
`kbench mma exact`, `kbench mma read` with the card's own read shapes,
`kbench mma shapes` and the read again in the fastest, the 46-token gate of UD-IQ4_XS without the units, with the dense
products on them and with every product (`--vram-gb 3 --ram-gb 6 --still --batch 46 --long 1`, beside this PC's hashes
and traces of the same: `34286109e22fc77f`, `9f24dfccda66138d`, `fb625e3b9c85290b`), and a long text of 8,192 tokens read
at once without the units and with them in turn (A B B A), with `KEYHOLE_TIMES` for the GPU's own time. Rehearsed on the RX
7900 GRE with its own build, in two rig jobs: every step ran, the check refused the units with one input changed, the three
hashes and every line of the traces as above, and the long read at 1,466.82 and 1,462.98 tok/s without the units, 1,533.71
and 1,531.88 with them (a layer up to its picks 20.6 and 20.8 ms, 18.6 and 18.7), the 32 tokens written after it the same in
each pair of runs and the same first 24 between the two.

#### Not done, not checked

- Two NVIDIA cards have run the units: an RTX 3070 Laptop GPU (driver 616.92) and an RTX 3090 (driver 621.01,
  [cards.md](#the-matrix-units-on-the-rtx-3090), "The matrix units on the RTX 3090"). Another card's or driver's units are taken only where the
  load's check gives every output the CPU's bits; their speed there is not measured, and the shapes are the two cards'.
- On the laptop the 46-token gates print other hashes than this PC's, with the units and without them (NVIDIA's other
  kernels round otherwise from the first layer on); the picks and the KL are the reference's. The hashes of record are
  this PC's.
- The slow layers of the reads without the units (above) are not explained. The reads with the units never showed them,
  which does not show that they cannot.
- The first load after an update compiles the units' kernels and their check's: 24.4 s for 12.5 on the laptop, once; the
  driver keeps them after.
- NVIDIA's arrangement on AMD's units is slower than AMD's own (with UD-IQ4_XS's experts by expert on the units too, the
  test's long read at 1,361.47 and 1,355.40 tok/s for 1,460.75 and 1,461.84 without the units, a layer up to its picks
  21.5 ms for 20.7): AMD's units never take it.
- A shape for each product, and the limbs made once for a band of tiles of rows, are estimates (above), not built.
- Flash-Next's products on NVIDIA's units are not measured; its words keep `KEYHOLE_MMA=0` as on AMD's cards.
- Steps, short runs and pieces of fewer than 512 positions keep their kernels on both kinds of units.

## An RTX 3090

Issue [#18](https://github.com/iTroy0/Keyhole/issues/18): an RTX 3090 (24 GB, driver 32.0.16.2101), an i7-13700K and 32 GB of RAM,
Windows 11, wrote UD-IQ4_XS's code reply at 144.9 tok/s in 0.1.17's **Measure this PC**, where the reference PC writes 252.6. Two
runs of a set of tests on that PC, on 2026-12-17 and 2026-12-18, found why, and measured the kernels 0.1.19 takes there. The
second run's engine was the build of the public main before 0.1.19, with the shapes below given as variables; 0.1.19 takes the
same shapes by itself on NVIDIA's cards. Every run of the engine below wrote the same tokens as the RX 7900 GRE. A third run, on
2026-12-18, tested the matrix units there ("The matrix units on the RTX 3090", below).

### What it measured

The engine's runs had the app's settings for UD-IQ4_XS ([benchmarks.md](benchmarks.md#qwen4-35b-a3b)) with `--ctx 32768 --ram-gb 8`:
a reply of 1,500 tokens to the code prompt, the 1,200-token wiki text in pieces of 300, and 8,192 tokens of the documents read at
once. Tokens a second:

| | 0.1.18's kernels and VRAM count | 0.1.19's VRAM count and experts' kernels | and the card's own shapes |
|---|---:|---:|---:|
| Writing, 1,500 tokens | 100.9 | 174.5, 155.6 | **245.5, 249.2** |
| Reading in pieces of 300 | | 494.4 | **887.4** |
| Reading 8,192 tokens at once | | 433.4 | **1,139.8** |

- **The VRAM count.** Windows' driver gave the engine a budget that left out about half of the 2.1 GB other programs held: the
  card was filled by 1.1 GB more than it holds, Windows moved as much into RAM, and a conversation's six prompts were read at
  189 tok/s. The engine now counts what all programs hold by Windows' counters (`Gpu::vram`, `engine/src/pdh.rs`). Six requests of
  2,731 to 3,661 tokens at a context of 262,144 with 0.6 GB left free were then read at 365 tok/s (the first) and 665 (the
  other five), and written at 143 to 157.
- **The experts' kernels**, each input read once for several rows (`kbench kqwide`): gate and up of a layer's eight picks 18.4 us
  for 41.6 as built, down 12.0 for 23.2 (results/writing.md, "By card and packing").
- **A written token's kernels** (`kbench writes MODEL HEAD 3`, 64 s there): a pass of 4 positions 6.28 ms for 8.48 as built, of 8
  10.18 for 15.31; a draft step's matrices 120 us for 638. A dispatch whose workgroups a buffer gives cost 4.18 us through wgpu
  and 1.18 past it (`chain=raw`).
- **A read's kernels** (`kbench reads MODEL 4`, 20 s): the fixed products of a layer 10.3 us a position for 23.0 as built.
- **The six requests with both sets** were read at 1,032, 1,012, 1,119, 881, 691 and 641 tok/s and written at 182 to 211; with
  `KEYHOLE_PRIORITY=1` (VRAM at the highest priority) at 516 to 1,129 and 175 to 215.
- **The matrix units**: `kbench mma wide` measured int8 products of 16 x 16 x 32 at 305.5 T multiply-adds a second, every sum
  right; the units' real rate there is about half of that. That kernel kept one component of each product's 16 x 16 sums,
  and the driver computed only the half of each product that component is in: on an RTX 3070 Laptop GPU the same kernel
  gave 153.5 T and one that keeps every component 76.1 T (results/cards.md, "The RTX 3070 Laptop GPU's second run"),
  as NVIDIA's 1,024 int8 multiply-adds a clock an SM give, where for the 3090 NVIDIA gives 284 int8 TOPS (142 T
  multiply-adds a second). The engine's kernels for the units were written for an inner size of 16 then; those for 16 x 16
  x 32 came after (results/cards.md, "A long piece's products on NVIDIA's matrix units"), are taken by default where the
  load's own check of them passes, and measured 149.8 T on this card with every component kept (below).

### The matrix units on the RTX 3090

The third run (2026-12-18, `results/cache/rtx3090/int8-3090-1`, 10 minutes 42 s) took the engine with NVIDIA's units on by
default, the driver 621.01, the PC with 7 GB of its 32 GB of RAM free and 2.9 GB of VRAM held by other programs at its start.
The same steps as the RTX 3070 Laptop GPU's two runs (results/cards.md, "A long piece's products on NVIDIA's matrix units"),
and a written reply's parts.

- **Taken and exact.** The load's own check passed its 12 kinds: 0.6 to 2.6 s where its kernels were new to the driver for that
  program, 15 to 52 ms after. It refused the units with one input changed. `kbench mma exact`: 102 of 102 kernels gave every
  output the CPU's.
- **The rate.** `kbench mma wide`: 149.8 T int8 multiply-adds a second with chains of a B each and every component kept, 149.4 T
  with A and B loaded anew each round; 306.4 and 307.3 T with one component kept, the half product the record above explains.
  82 SMs of 1,024 int8 multiply-adds a clock give 161 T at the 1,920 MHz the card ran at then.
- **The same bits as the laptop's.** The three 46-token gates (`--vram-gb 3 --ram-gb 6 --still --batch 46 --long 1`) printed
  the RTX 3070 Laptop GPU's hashes: `0837812795a3ad78` without the units, `c5847a05a89d0e2e` with the dense products on them,
  `7826118c3313b426` with every product; all 1,840 picks the reference's and a KL of -1.0e-9. So NVIDIA's two cards give each
  other's bits, and both part from the RX 7900 GRE's from the first layer on, the units or not (NVIDIA's other kernels round
  otherwise).
- **A long read.** The 8,192 tokens of the documents at once (`--ctx 32768 --ram-gb 8`, every expert in VRAM), without the
  units, with them, with them, without them: 687.60, 1,302.31, 1,314.45 and 389.47 tok/s; on the GPU's clock a layer up to its
  picks 30.9, 21.8, 21.6 and 71.2 ms and the experts by expert 0.89, 0.60, 0.56 and 2.40 us a pair (the medians of the
  pieces); the 32 tokens written after it the same in all four. The second run read the same text at 1,139.8 tok/s without
  the units.
- **Every read the same numbers where the same experts are in VRAM.** 4,096 tokens, every layer's hashes kept: with VRAM's
  experts pinned (`--vram-gb 12`, 7,042 experts), three reads with the units the same in every line of 245 (logits
  `a26c12470444c9a1`) and two without them (`d82516c101819f63`); not pinned (all 10,240 in VRAM), two with the units
  (`3d5f3971f65f9269`).
- **Where the units' time goes** (`kbench mma parts`, 64 × 64 with tiles of 2 × 2), us a position of a layer's fixed
  products at 2,048 positions: 8.737 as taken, 4.692 without the limbs (46% less), 7.354 without the epilogue (16%), 3.240
  without both (63%), 9.613 with the limbs made ahead. The limbs are the larger part here too.

#### The shapes, on two cards

us a position of a layer's fixed products by piece of 150, 512, 1,024 and 2,048 positions (`kbench mma shapes`, each card's
own search, its shapes timed in turn in one process):

| | 150 | 512 | 1,024 | 2,048 |
|---|---|---|---|---|
| RTX 3090, 64 × 64, tiles of 2 × 2 | 34.295 | 14.284 | 11.953 | 10.666 |
| RTX 3090, 64 × 64, tiles of 2 × 1 | 24.570 | 11.857 | 9.736 | 8.685 |
| RTX 3070 Laptop GPU, 64 × 64, tiles of 2 × 2 | 30.247 | 17.679 | 15.825 | 15.720 |
| RTX 3070 Laptop GPU, 64 × 64, tiles of 2 × 1 | 30.027 | 17.746 | 15.924 | 15.986 |

Each card's search took its own: the laptop 2 × 2, the 3090 2 × 1, and both 128 × 32 with tiles of 2 × 2 for the experts by
expert. The laptop's choice took 20 to 23% longer on the 3090 from 512 positions on, the 3090's 0.4 to 1.7% longer on the laptop;
so NVIDIA's units now take tiles of 2 × 1 (`mma::WIDE_SHAPE`), and one card's search was not enough to choose. The 3090's own
processes varied too: 2 × 2 took 10.774 and 8.737 us at 2,048 in two other processes (`kbench mma read`, `kbench mma parts`),
2 × 1 8.732 in a third. In tiles of 2 × 1 the units matched the read's kernels at 512 positions (11.738 us for 11.685) and
gained from 1,024 on (9.652 for 11.830); the experts by expert gained from 1,024 on (0.647 us a pair for 0.812), not at 512
(1.007 for 0.879), as on the laptop: the units' starts stay 512 and 1,024.

#### Speeds that varied, the same numbers each time

The repeated reads gave the same numbers at very different speeds: with the units and VRAM pinned 1,353.92, 1,090.68 and 780.19
tok/s; without them 490.77 and 992.51; with them, not pinned, 610.74 and 1,315.11. The card's clocks (`nvidia-smi`, four times a
second) lined up with each read's own window, after its load: every read ran at P2 with the memory at 9,501 MHz (two of them
4 to 5% of the time at P5); the P5 state with the memory at 810 MHz came in the loads, while the card waited for the drive and
the CPU. The engine's own timings show two causes:

- **Without the units, the GPU's own work slowed in bursts.** A layer up to its picks took 30.9 ms in the first long read
  without the units and 71.2 in the last (most of one piece's layers at 90 to 108 ms where its first took 25 to 29, the other's up to 646 ms), and one
  layer of the first pinned read without them 955.8 ms where the others took some 29; the card 100% busy at its full clocks
  meanwhile, drawing 266 W where the fast read drew 339. In none of the seven reads with the units did the GPU's time up to the
  picks move (21.1 to 23.1 ms). The laptop showed the same, without the units alone. In `kbench mma read` the read's kernels
  took 15.068 us a position in one process and 12.056 in another, the units 10.774 and 8.732 (other shapes).
- **With the units, the GPU waited for the CPU.** The GPU's own work was the same in every read, but its layers took 71.4 to 74.4
  ms from one to the next in the fast reads and 88.0 to 159.9 in the slow ones, the time between a layer's picks and its shared
  expert growing from 38.6 to 117.1 ms. The CPU's part of a layer, for the same experts, took 6.4 ms in the first pinned read
  and 22.4 and 31.2 in the next two; with every expert in VRAM, 7.1 to 7.8 ms in the slow free read for 2.2 to 2.3. The
  loads with 8 GB of RAM for experts asked 1.6 to 3.1 s for it: the PC had no more free at first.

What would show the causes: for the bursts, the read's kernels timed alone round after round, in one process for minutes and in
many processes, beside the card's clocks and Windows' counters of its memory (a placement of buffers that some kernels meet
badly, or memory moved by Windows, would show there); for the CPU, its cores' load and clocks while it slows and which cores
run the engine's threads (the i7-13700K has eight performance cores and eight efficiency cores, and Windows' power throttling
moves a program it sees as in the background to the latter), the PC's free RAM and hard page faults, and the same read with the
engine opted out of power throttling. Within the engine's reach, estimated and not built: the units, now on by default there,
take a long read's products off the kernels that slowed; a pass that does not wait for the CPU at each layer where every expert
is in VRAM would not feel the CPU's slowness; and the engine could opt out of power throttling and lock less RAM where VRAM holds
every expert (here 8 GB for experts it never used).

#### Writing

The reply of 1,500 tokens to the code prompt was written at 166.34 tok/s at a context of 32,768 (every expert in VRAM) and
157.26 at 262,144 (`KEYHOLE_KV16=1 KEYHOLE_KVRAM=1`, 9,659 experts in VRAM), where the second run wrote it at 245.54: the same
tokens, in the same 420 passes of 3.57 tokens. A pass that checked 4 positions (209 of them), ms, this run and the second
(`KEYHOLE_TIMES=2`):

| | this run, 32,768 | the second run, 32,768 | this run, 262,144 |
|---|---:|---:|---:|
| the pass | 21.2 | 13.4 | 27.7 |
| the GPU: the layers up to their picks, their experts, the output | 7.59, 3.95, 0.73 | 6.47, 4.04, 0.69 | 7.35, 3.98, 0.71 |
| the GPU idle until the CPU's sums | 4.02 | 0.30 | 9.93 |
| the CPU: encoding and submitting | 9.35 | 4.21 | 9.65 |
| the CPU: the experts it computes | 0.02 | 0.00 | 5.57 |
| from the layers' end to the wait for the logits | 2.56 | 0.89 | 2.75 |
| the caller's picks | 0.81 | 0.25 | 0.70 |
| waiting for the drafts | 1.42 | 1.00 | 2.03 |

The GPU's kernels took about 9% longer than in the second run (`kbench writes`: a pass of 4 positions 6.82 ms for 6.28), the
CPU's part of the same work two to three times as long; with every kernel timed (`KEYHOLE_JOBS=1`) a layer's commands took 606
us to make at the median for 338, and a draft step's 1.21 to 1.40 ms for 0.56 to 0.72, where its GPU time is 0.44 ms. So the
GPU starved for the CPU, which slowed as in the reads above; why is not known.

The levers, from these numbers, estimated and not built:
- **Commands made once and given again** (the raw Vulkan path): the 9.35 ms a pass of encoding leaves the CPU; with the GPU no
  longer waiting 4.02 ms for it, a pass would come near the GPU's own 12.3 ms and some 2 ms between passes: some 230 to 240
  tok/s in this run's state, and the writing no longer bound to the CPU's speed.
- **A pass that does not wait for the CPU at each layer** where every expert is in VRAM: the GPU's 4.02 ms idle (19% of a pass
  here, 2% in the second run) and its 40 hand-off signals (4.1 us each, 0.16 ms a pass); its commands must still be made
  ahead of the GPU, at 234 us a layer here for the GPU's 307.
- **The drafts' chain on the raw path** (`chain=raw`): a dispatch whose workgroups a buffer gives costs 1.18 us past wgpu for
  4.20 through it (`kbench writes`, as in the second run): some 0.1 ms a pass on the GPU, where a draft step's commands cost
  the CPU 1.2 to 1.4 ms.
- **A pass's end** (from the layers' end to the logits, the caller's picks, taking back): 3.6 ms a pass here, 1.2 in the second
  run.

### Not explained

In two of the eighteen requests with the shapes (and in the first run), from a moment on every layer of a read took about twice
its time for a few seconds, the memory's controller mostly idle and the card at its power limit, then went back. The card held
24.5 GB of the 25.0 it gives programs at the time; with 12 GB for experts (`--vram-gb 12`) the reads stalled in other ways (some
experts were read from the drive) and showed nothing comparable. What causes it is not known. An RTX 3070 Laptop GPU's long
reads showed slow layers of the same kind in all four reads without the matrix units and in none of the eight with them, the
card 100% busy and at no lower clock (results/cards.md, "Every read the same numbers, where the same experts are in VRAM").
The third run here showed it again without the units alone, and the CPU slowing beside it ("Speeds that varied, the same numbers
each time", above).

### Not checked

No other NVIDIA card ran these shapes. The VRAM count and the shapes were not run there as 0.1.19 itself takes them, only as the
variables that name the same shapes (`KEYHOLE_STEP_SHAPES`, `KEYHOLE_READ_SHAPES`). Only UD-IQ4_XS was run. The units' tiles of
2 × 1 were checked against the CPU on the 3090 (the load's check, and every output of `kbench mma read`'s products), not on the
laptop, whose load checks them before it takes them; the long reads and the replies on the 3090 ran with tiles of 2 × 2.

## A second PC: RX 9070 XT (RDNA4) and Ryzen 9 5900X (no AVX-512)

**Status:** measured on 2026-12-09 and 2026-12-10, one rig job at a time, on a PC other than
`rig.json`'s. Its first records: what the card's matrix units give, five GPU tests that failed on its
driver and the change that makes them pass (`engine/src/unroll.rs`), kbench's plain read in AVX2 so
that `ram`, `pcie` and `kq` run on a CPU without AVX-512, this PC's RAM and PCIe, the VRAM left spare,
and three ideas that gave nothing here. The model gates' check files were not on this PC, so those
gates were not run (below, "The checks run").

| Part | This PC | `rig.json`'s |
|---|---|---|
| GPU | AMD Radeon RX 9070 XT, 16 GB, RDNA4 (gfx1201), Vulkan through wgpu 24 | RX 7900 GRE, RDNA3 |
| CPU | Ryzen 9 5900X, 12 cores, 24 threads, Zen 3: AVX2, FMA, F16C, no AVX-512 | Ryzen 7 7800X3D, AVX-512 |
| RAM | 32 GB of DDR4 | 32 GB of DDR5-6000 |
| Drive | the model files on G:, read at 3.37 GB/s at the load (the engine's own line) | 5 to 6.6 GB/s |

Variables as in [README.md](README.md), and:

```
MUX=$MAIN/models/Qwen4-35B-A3B-UD-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
HEAD4Q=$MAIN/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf
F=engine/fixtures
K=engine/target/release/kbench.exe
# The qwen4-35b-iq4xs word as chat.sh runs it, with KEYHOLE_TIMES:
W="KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0
   KEYHOLE_WARM=share KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1"
env $W $E run $MUX $F/qwen4-35b-warm-wiki-1200.bin PROMPT --tokens N --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8
```

`PROMPT` is the code prompt (`$F/qwen-code-prompt.bin`, 1,354 tokens) or, for reads, the first 64,000
bytes of `docs/architecture.md`, `engine/src/qwen4/step.rs` and `docs/negative-results.md` as they were
at `f5f837d`, put together in that order (17,814 tokens, made with `$E tokens $MUX @TEXT OUT.bin`).

A run of several values "in turn" is the command above once for each value in one rig job, the
value set in the environment (`-`: not set); the text a run wrote is compared by the md5 of its
`written: [...]` line, `6c27cc72e1f3` for the code prompt's 600 tokens in every run of this record.

### The card's matrix units

`$K mma probe`: the driver lists products of 16 × 16 × 16 at a subgroup's scope, f16 into f16 or f32
and int8 or uint8 on either side into int32, and runs the kernels in subgroups of 64 threads, each
holding 4 components of a 16 × 16 matrix of 32-bit numbers: what `mma.rs` is written for, so the
units are on (`matrix units enabled: true`). Which components a thread holds is not RDNA3's (thread t's
first four: 0, 16, 32, 48 for thread 0, then 1, 17, ...; threads 16 to 31 begin at 128); `product`
reads that from the units at run time, so it needs nothing new. int8 × int8 into int32: 256 of 256
components as the CPU's; f16 × f16 into f32 also 256 of 256 here, where the RX 7900 GRE gave 70 of
256 (`docs/negative-results.md`, "f16 limbs on the card's matrix units"): not taken further, since a
form of the products that holds on one card and not on another would give each card its own bits.

`$K mma rate 2000 8`: int8 into int32 **125.8 T** multiply-adds a second (4.269 ms, 11.7 clocks a
product a SIMD), f16 into f32 67.5 T; the RX 7900 GRE did 47.7 T for both (`results/reading.md`).

### The unit tests on this card: five of the GPU's failed, and why

`cargo test --release --offline --manifest-path engine/Cargo.toml` at `f5f837d` and at `1b9f48f`: 172
passed, 8 failed, the same 8.
Three are the K-quant tests whose harness asserted AVX-512 (`kquants.rs:1199`, "this PC's CPU has
AVX-512, which the tests are for"; since 2026-12-10 it checks the AVX2 path alone on a CPU without
AVX-512, not run on one since). The other five tested the GPU's kernels, and each failed alone
(`-- --test-threads=1 NAME`), and with `KEYHOLE_MMA=0` (so not the matrix units):

| test | what it said |
|---|---|
| `qwen4_kernels::tests::products_give_each_position_the_same` | `batch, period 5` (tests.rs:337) |
| `qwen4_kernels::tests::top10_is_the_cpus` | `n 65569, the 2-th`: place 245 where the CPU has 11, both logits 9.75 (of equal ones the first place should come first) |
| `kquant_kernels::tests::experts_for_a_run_alone_and_by_expert` | `Q4k and Q4k: off by 18330.596 of 1319648.9` |
| `kquant_kernels::tests::dense_products_of_a_step_and_of_a_batch` | `Q4k 512: 8 x 4, a run of 8: not a step's bits` |
| `qwen4::direct::tests::the_kernel_lays_out_what_split_does` | `the kernel's layout differs from split's` |

The cause (driver 32.0.31044.16; on 32.0.32029.2010 four of the five still fail, "The checks
run"): a function's array (`var x: array<T, N>` in a kernel)
written or read at a place a loop's counter gives comes out wrong. TOP10's first round, before any
merge, already gave threads past the first 64 lists whose logits and places had parted (54 of its 64
parts differed from the CPU's); taking out its insertion's early test changed nothing. SPLIT's nine
words read into such an array in a loop laid out other bytes; read as nine named loads, the test
passed. The products of runs of positions keep their sums in such arrays.

The fix, `engine/src/unroll.rs`: where a loop of a count known from the source's constants and the
pipeline's overrides indexes one of the kernel's function arrays, it is written out as that many
blocks, `{ let i = 0u; BODY } { let i = 1u; BODY } ...`, the same statements in the same order at
constant places. `Gpu::new` runs TOP10's first round on 65,569 logits against the CPU
(`loops_as_written`); only where that is wrong are kernels compiled unrolled (`Gpu::kernel` and
`direct.rs`'s own pipeline), and it says so. `KEYHOLE_UNROLL=0` compiles them as written, `=1`
always unrolled. A card that passes the probe compiles the same WGSL as before: its bits cannot
move. The RX 7900 GRE passes it: on the reference PC no run printed the probe's line, and the gates
gave the hashes they gave before ([archive/writing-history.md](archive/writing-history.md#on-the-reference-pc), "On the reference PC"). (A probe of SPLIT's statements alone came out right in a
kernel of its own, so it could not be the probe.)

With it, `cargo test --release --offline --no-fail-fast --manifest-path engine/Cargo.toml`: 180
passed, 3 failed, the three AVX-512 harness tests. The five pass.

What it costs, the code prompt and 600 tokens with `KEYHOLE_UNROLL` in turn `- 0 - 0` (`-`: the
probe's choice, here unrolled), the text the same in all four:

| | written tok/s | read tok/s |
|---|---|---|
| unrolled | 133.57, 132.16 | 646.29, 644.26 |
| as written | 131.08, 121.38 | 633.02, 627.77 |

and the 17,814-token read (2 tokens written) 820.16 tok/s unrolled, 832.28 as written, the
same text. So no cost seen beyond the drift between runs. A first form that wrote out every loop of a
constant count, arrays or not, read at 96.82 tok/s for 662.76 and was dropped. That the text was the
same unrolled and as written says these prompts did not reach the wrong cases; it does not say the
card was exact before.

### kbench on this PC

kbench's plain read (`sum`, `bin/kbench/cpu.rs`) now has an AVX2 form that it takes where the CPU has
no AVX-512, so `ram`, `pcie` and `kq` run here. One rig job:
`$K ram 4; $K pcie 512 4; $K kq $MUX 4 250 1` (GB/s, best and median):

- **RAM (DDR4)**: one thread 31.3; 2 to 16 threads 39 to 43 in one long stream; every expert once in
  random order in runs of 921,600 bytes 43.9 to 45.1. Shared as `cpu::experts` shares a call of five
  experts: 42 to 44 GB/s at 6 to 16 threads, 63.4 us an expert at best. So **about 44 GB/s is this
  PC's read ceiling**, where 12 threads already reach it, and about 64 us an expert of 2.8 MB is the
  floor for a CPU expert at any kernel speed.
- **PCIe, RAM to VRAM**: 14.2 GB/s in one copy, 13.5 in pieces of 921,600 bytes, and the same
  (14.1, 13.4) beside 12 CPU threads reading RAM, which then got 28.8 GB/s for their 42.4 alone.
- **kq** (the UD-IQ4_XS experts, 12 threads): the plain read 41.5 GB/s, 41.0 us an expert; the
  kernel 28.8 to 33.5 us a call, 41.6 to 45.0 us a call of one expert, 366.8 to 391.2 us a call of
  eight (about 46 to 49 us an expert).

So the kernel of a call of 8 runs at about 0.9x the plain read's time an expert: the CPU's experts
are close to RAM's ceiling already, and what a call costs beyond that is its fixed 29 to 34 us.

## Cards before RDNA: a hand-off that did not wait (2026-12-29)

**What was reported** ([issue #56](https://github.com/iTroy0/Keyhole/issues/56)): a Radeon Vega Frontier Edition 16 GB (gfx900), Windows 10, driver 26.12.1, a Core i5-9600K, 16 GB of RAM, Keyhole 0.1.29 and 0.1.30. NemoChonk-Nano's GSQ-RCO-IQ3_XXS read its prompt and then ended in a panic, since no score of the next token was a number;
its tune ended where the engine had counted a layer's picks and then found one more than it had counted. Qwen4-35B-A3B's UD-IQ4_XS wrote 34.5 tokens a second and most of its words two or three times: `defdef is is_prime_prime`, `return return return False False False`.

**The cause.** In the middle of a run the card tells the CPU by an event that numbers it needs lie in RAM. Before the event stands a barrier that makes them visible to the CPU, and it named the CPU's stage alone as the one that waits, which is all that Vulkan asks for. AMD's driver for these cards takes such a barrier for one that waits for nothing
(its public source: XGL's `VkToPalWaitPipePoint` makes the stage the bottom of the pipe, and PAL's `BarrierMgr::IssueSyncs` for gfx9 reads that as "no waiting at all of any kind"). It has the card's cache written out at once, while the kernels still fill it, and the event is set with the last numbers still in the cache. The CPU then reads what
stood in RAM before.

Two things speak for it:

- **What went wrong on the Vega is what goes by such a barrier.** While Qwen4-35B-A3B writes, each layer's hand-off names the kernels' stage too, for other kernels wait there as well, and those were right: the text makes sense. The hand-off of the scores at the end of a pass names the CPU's alone: the CPU found the scores of the word before
  and picked that word again. All of NemoChonk-Nano's name the CPU's alone.
- **An RX 7900 GRE's driver waits either way.** Radeon GPU Profiler 2.7.1 on a written reply (UD-IQ4_XS, 2,600 tokens): at the scores' hand-off the driver waits for the kernels and then writes the cache out, with the CPU's stage alone and with the kernels' beside it. So no newer card has shown it.

**The change** (`seen_by_cpu` in `engine/src/gpu.rs`): on AMD's cards whose smallest subgroup is not 32 threads, which are those before RDNA, every such barrier names the stages of kernels and copies beside the CPU's. On all other cards not a command changes. `KEYHOLE_SEEN_WAITS=1` does the same on any card and `0` on none.

**Checked** on an RX 7900 GRE with `KEYHOLE_SEEN_WAITS=1` against `0`: the same 2,600 tokens of a drawn reply (UD-IQ4_XS, `$E run` with the head and `--seed 1`), and with it the gates of NemoChonk-Nano's IQ3_XXS, of UD-IQ4_XS and of UD-IQ4_XS with a long piece's kernels print the hashes they print without it (968cf8e459cd6fd1, ccedd55e2892fec9,
8f8134b1e8640777).

**On the card that reported it**, with release 0.1.32: UD-IQ4_XS answers the same question without a doubled word, and NemoChonk-Nano's IQ3_XXS reads and writes without a panic. The tune of UD-IQ4_XS ran its session through, 320 written and 18 read runs, with every layer's numbers the same each time ([issue #62](https://github.com/iTroy0/Keyhole/issues/62)).
The first tune of NemoChonk-Nano ended without a result: a run of 256 positions from 436 on gave other numbers when it was run again with the same shapes, both times with 28 experts computed by the CPU and 4,250 sent to the card. The second one, with the drafting head loaded, went through (96 written and 12 read runs).

An RX 7900 GRE read 300, 1,100 and 2,500 tokens eight times each, 16 written behind each, with one hash a length (release 0.1.32, `$E again $MG-IQ3_XXS.gguf $F/nemo-warm-1200.bin $F/nemo-long-16k.bin --ways 300,1100,2500 --times 8 --ram-gb 8`).

**Not found yet:** what gave the other numbers on the Vega. **Not checked:** what the waits cost.

## Where a card's threads hold a matrix, by chip (2026-12-29)

**Status:** Read from AMD's own compiler for nine chips; the drivers of two cards agree with it. Faster reading's kernels are written for both orders since this day, and the load asks the card which it has.

A subgroup of 64 threads holds a matrix of 16 x 16 numbers in parts. A kernel may read and write its thread's part by itself, which saves workgroup memory and barriers, but which numbers those are is the driver's affair. For thread t, with row and column counted from 0:

| | RX 7600 to 7900 XTX (gfx1100, 1101, 1102), Radeon 780M (gfx1103), 840M to 890M and Strix Halo (gfx1150, 1151, 1152) | RX 9060 to 9070 XT (gfx1200, 1201) |
|---|---|---|
| sums, 32 bits | rows 4 j + t / 16 of column t % 16, j from 0 to 3 | rows b + j of column t % 16, with b = 0, 8, 4, 12 for t / 16 = 0, 1, 2, 3 |
| a factor of 16-bit floats or of 8-bit numbers | all 16 numbers of a line: row t % 16 on the left side, column t % 16 on the right | 4 numbers of that line: b + j |

The load's probe (`mma::probe`) reads a matrix whose number at (r, c) is 16 r + c out of workgroup memory. The addresses in its machine code are the numbers each thread holds:

```
KEYHOLE_MMA_MODEL=vulkan KBENCH_SPV=probe.spv $K mma probe          # the probe for another chip's compiler; no GPU
rga -s vk-spv-offline -c gfx1100 -c gfx1101 -c gfx1102 -c gfx1103 -c gfx1150 -c gfx1151 -c gfx1152 -c gfx1200 -c gfx1201 --isa ISA.txt --comp probe.spv
```

`rga` is the Radeon GPU Analyzer 2.15.1. On gfx1100 the four numbers come from bytes 4 t, 4 t + 256, 4 t + 512 and 4 t + 768, on gfx1201 from 64 b + 4 (t % 16) and 64, 128 and 192 behind it. The RX 7900 GRE's driver gives the first order at every load, an RX 9070 XT's under Windows gave the second ([above](#the-cards-matrix-units)).

**What went wrong with it.** Release 0.1.31's Faster reading wrote each thread's sums where the first order has them, and asked only whether the card has AMD's units. On an RX 9070 XT (Linux, Mesa 26.3.2, [issue #60](https://github.com/iTroy0/Keyhole/issues/60)) UD-IQ4_XS's gate in a long piece's kernels gave 1,840 of 1,840 picks other than the reference's
with `KEYHOLE_READ16=1`, and none in exact mode; a prompt of 4,056 tokens ended in "no score of the next token is a number". On an RX 9070 (Windows, [issue #58](https://github.com/iTroy0/Keyhole/issues/58)) a measurement ended. Exact mode's kernels for these places have asked since 2026-12-19 (`mma::Way::placed`).

**The kernels for both orders** are @Sharkjpg's ([#61](https://github.com/iTroy0/Keyhole/pull/61)). `mma/lay.rs` asks the card once at the load which numbers a thread holds of a factor on the left, of one on the right and of the sums; the products, the experts, the mixers' outputs, the delta rule and the indexer's scores in 16 bits take their places from the answer. With
an order that is neither of the two, prompts are read exactly, in exact mode's pieces, and the load says so; `engine gpu` says `faster_reading` false, and the app shows no switch. On his RX 9070 XT (Ryzen 9 5900X, Mesa 26.3.2), UD-IQ4_XS:

| | 0.1.31 | with #61 |
|---|---|---|
| the unit tests of the 16-bit products and experts | 5.5 and 1.5e-2 of the sizes off | pass (at most 3e-3 and 4e-3) |
| the gate in a long piece's kernels with `KEYHOLE_READ16=1`, against the reference | 1,840 of 1,840 picks differ, KL 12, the same likeliest token at 0 of 46 | 23 differ, KL 2.0e-5, 46 of 46 |
| a prompt of 4,056 tokens | "no score of the next token is a number" | answered |
| prompts of some 4,060 tokens, four reads in each of two loads a way | | 1,301 to 1,632 tok/s with it, 1,369 to 1,480 in exact mode: no gain shown |

**On the RX 7900 GRE not a bit moved**, by the engine before the change and the one after it, UD-IQ4_XS. The gate's 46 tokens in a long piece's kernels gave the same hash of all logits, exactly and with `KEYHOLE_READ16=1`. A read of 16,384 tokens with `KEYHOLE_READ16=1`, the experts held in place, left the same picks at every position
(`--learn`, 5,248,016 bytes) and the same logits of 16 tokens written behind it (`--save`). In turn, as the app starts it, that read went at 3,102, 3,167 and 3,151 tok/s after and at 2,947, 3,185 and 3,150 before.

```
KEYHOLE_READ16=1 KEYHOLE_VRAM_CPU=0 $E run $MUX $F/qwen4-35b-warm-wiki-1200.bin $F/qwen-long-16k.bin --tokens 16 --ctx 32768 --ram-gb 14 --vram-gb 6 --still --batch 1280 --learn PICKS --save RUN
```

Every kernel on the matrix units that a start of UD-IQ4_XS (35) and one of UD-Q3_K_XL (33) makes for the second order was written out by a measuring build and built by the Radeon GPU Analyzer for gfx1200 and gfx1201: none failed, and none ran out of registers.

**Under Windows**, 0.1.32: an RX 9070 read 16,384 tokens at 3,307.8 tok/s with it and at 2,273.2 without, an RX 9070 XT at 3,793.6 with it ([benchmarks.md](benchmarks.md#other-pcs)).

**Under Linux on an idle PC** it is faster too. The runs above were made beside other programs. The same RX 9070 XT, release 0.1.32, UD-IQ4_XS, a context of 65,536, 16,384 tokens: 2,224 tok/s twice for 1,853 in exact mode (+20%); 4,096 tokens at 2,069 to 2,090 for 1,717 to 1,723 and 32,768 at 2,221 to 2,233 for 1,817 to 1,818, in a build with a change to the CPU's threads that touches no kernel
([issue #70](https://github.com/iTroy0/Keyhole/issues/70)). With `KEYHOLE_SHARED=1` besides, 2,285 and 2,291; with that alone 2,003, the same tokens as without it. The 200 tokens written behind a prompt read so came 9 to 16% slower than in exact mode at 4,096 and 16,384 tokens; why is not known.

**Not checked:** the forms of the kernels are those chosen on an RX 7900 GRE. An RX 7000 or a Radeon 780M to 890M under Linux: nobody has said what order Mesa gives them, and the load's question settles it on each card.

## What the driver does wrong on the RX 9000 cards (2026-12-29)

**Status:** Read from the machine code that two of AMD's Windows drivers make for an RX 9070 (gfx1201), on a PC that has another card, and run there by an emulator. Since then the reporter's RX 9070 has read Qwen4-35B-A3B with Faster reading under that driver on release 0.1.33, without the fault ([issue #80](https://github.com/iTroy0/Keyhole/issues/80)).

**What was reported** ([issue #76](https://github.com/iTroy0/Keyhole/issues/76)): an RX 9070 16 GB under Windows with driver 32.0.32029.2010, Qwen4-35B-A3B-Uncensored with its experts in IQ4_NL, Faster reading on (`KEYHOLE_READ16=1`). The load went well, 2,137 tokens were read, and then no score of the next token was a number. An RX 9070 and an RX 9070 XT
with driver 32.0.32031.5009 read with the switch on without a fault ([#58](https://github.com/iTroy0/Keyhole/issues/58), [#63](https://github.com/iTroy0/Keyhole/issues/63), [#65](https://github.com/iTroy0/Keyhole/issues/65)).

**The cause** is that of [the unit tests that failed on such a card](#the-unit-tests-on-this-card-five-of-the-gpus-failed-and-why), which was not known until now:

- A kernel has its workgroup memory zeroed by the driver before it starts, as wgpu asks for. The driver's compiler puts that before the kernel's first block, and what the kernel declares there then counts as made while it runs.
- A variable of the kernel's own that is not in registers by then, an array or a vector that a loop fills number by number, gets a place on a stack in the card's scratch memory.
- On these chips an address there is a thread's own, but the compiler moves the stack on by the bytes of all 64 threads: 1,024 for four numbers, not 16. And it reserves 16 bytes a thread. So the first such variable lies at byte 16, the second at 1,040 and the third at 2,064, in the parts of other subgroups.
- One variable alone harms nobody: every subgroup's lies in a part that its owner does not use. Of two or more, one subgroup's second lies where the first of another does that runs at the same time.

Without the zeroing none of the 123 kernels that have workgroup memory puts anything there, with their loops as written.

The 202 shaders of that load, in the shapes that the reporter's card was tuned to, and how many have such places:

| the driver, the chip | as written | loops that index arrays written out (0.1.32) | and loops that index vectors |
|---|---:|---:|---:|
| 32.0.32029.2010, gfx1201 (RX 9070) | 33 | 7 | 0 |
| 32.0.32031.5009, gfx1201 | 0 | 0 | 0 |
| 32.0.32029.2010, gfx1101 (RX 7900 GRE) | 0 | | |

Of the seven, six are in exact mode too and have one variable each. The seventh is the preparation of the delta rule in 16 bits (`mma::delta16`), which Faster reading alone has, with three.

**What it did.** The machine code of the seventh, 12 workgroups side by side, their 48 subgroups a few instructions at a time in a random order and in parts of the scratch memory as on a busy card: 66 of the 49,968 numbers it writes were others than those of the newer driver's code. With the subgroups' places kept apart, none. With its loops written out, none, and nothing in scratch memory.

**The change:** `engine/src/unroll.rs` writes out loops that index a vector, as it did for arrays. Only a load whose probe finds the fault takes it; for every other driver and card each kernel is what it was. On an RX 7900 GRE told to do the same (`KEYHOLE_UNROLL=1`), the engine before and after it: UD-IQ4_XS's exact gate in a long
piece's kernels prints the same hash, `cf945904c446ecb1`, as without, and the reported file with Faster reading on writes the same 24 tokens behind 2,137.

**NemoChonk-Nano** has no such place: the older driver built its 438 kernels and the 53 more of a read in 16 bits for gfx1201 (`K nemo kernels G dir=DIR sixteen` with `KEYHOLE_UNROLL=1`; `G` its IQ3_XXS), and none puts anything into scratch memory.

**What was looked at besides, and was right:** the 42 kernels on the matrix units, in 16 bits and exact, by both drivers: the same numbers, and those of the IQ4_NL experts within 4.7e-4 of the largest true one in 16 bits and 3.6e-7 exact.

To repeat it with AMD's public tools (the Radeon GPU Analyzer 2.15.1 compiles as the older driver does):

```
KEYHOLE_KERNELS_DIR=DIR KEYHOLE_READ16=1 $E run MODEL WARM PROMPT ...     # each shader of a load into DIR/N.wgsl, its constants into DIR/list.txt
KBENCH_SPV=N.spv $K isa DIR/N.wgsl NAME=VALUE ...                         # one as SPIR-V, as the load hands it to the driver
rga -s vk-spv-offline -c gfx1201 --isa ISA.txt -a STATISTICS.csv --comp N.spv     # `s_add_co_i32 s32, ..., 0x400` moves the stack on, `scratch_store` and `scratch_load` use it
```

The drivers' own code came from their files (`amdvlk64.dll`), loaded by a small program with `AMDVLK_NULL_GPU=NAVI48:gfx1201` in its environment, through `VK_AMD_shader_info`; that program and the emulator, which knows the 160 or so instructions of these kernels, are not in the repository.

**Not checked:** older drivers than the two, but for the unit tests of 2026-12-09 and 10.

## NemoChonk-Nano's kernels of a read in 16 bits, as an RX 9000 card runs them (2026-12-29)

**Status:** Right numbers from the machine code that two of AMD's Windows drivers make for an RX 9070 (gfx1201), run by the emulator of [the section above](#what-the-driver-does-wrong-on-the-rx-9000-cards-2026-12-29). Such cards have run them since, on release 0.1.33 under Windows: 16,384 tokens read at 2,851 a second for the 1,435 of the same RX 9070 XT's exact read (IQ3_XXS, issues [#86](https://github.com/iTroy0/Keyhole/issues/86) and [#66](https://github.com/iTroy0/Keyhole/issues/66)), and at 2,613 for 1,197 on an RX 9070 (IQ2_XXS, issues [#79](https://github.com/iTroy0/Keyhole/issues/79) and [#77](https://github.com/iTroy0/Keyhole/issues/77)).

These cards hold a matrix on their units in another order than the RX 7000 cards, so a kernel that takes a matrix's numbers one by one is written for each of the two orders, and only the RX 7000's had been run. What was run: every kernel that Faster reading gives this model in place of an exact one, for
its six files, 131 in all, as a load on an RX 9000 has them. Random weights of each packing, 70 positions, experts that 64, 37 and 1 positions picked, the delta rule over 133 and 1,024 positions; the true numbers from the same statements on the CPU. The distances are in shares of the numbers' usual size (their root mean square):

| kernels | how many | the farthest number | usual distance, in the worst workgroup | the unit tests allow |
|---|---:|---:|---:|---:|
| products of a matrix | 81 | 2.4e-3 | 3.6e-4 | 6e-3 |
| the experts' first matrix with the activation | 19 | 7.3e-3 | 6.2e-4 | 1e-2 of the output |
| the experts' last matrix | 19 | 2.2e-3 | 3.8e-4 | 1e-2 |
| the inputs to 16 bits, the activation alone | 10 | the same bits | the same bits | the same bits |
| the delta rule, its preparation and then its walk | 2 | | state 6.6e-4, outputs 6.3e-4 | 2e-3 |

The code of both drivers, 32.0.32031.5009 and 32.0.32029.2010, stays within these distances (the older one's delta rule in three heads of 24). No kernel wrote a word beside its own or read outside a buffer.

**Not checked:** Linux's driver, whose compiler is another.

## The newer kernels of a read in 16 bits, as an RX 9000 card runs them (2026-12-31)

**Status:** Right numbers from the machine code of the same two drivers for an RX 9070, run by the same emulator. No speed. No such card has run them.

Faster reading got new kernels on 31 December: Muse Glimmer's ([how](glimmer.md#on-the-matrix-units)), and NemoChonk-Nano's and Qwen4-35B-A3B's with inputs by tiles ([how](reading.md#faster-readings-inputs-by-tiles-in-subgroups-of-32-threads-2026-12-31)). The unit tests wrote each of them out as such a card gets it, with its inputs, and what the RX 7900 GRE made of the same inputs with its own.
Of each kernel every workgroup was run, or the first, the middle and the last where there are more than 64. The farthest number of any, in shares of the numbers' usual size (their root mean square); the unit tests allow 4e-3 to 1e-2:

| kernels | how many | the farthest number |
|---|---:|---:|
| Muse Glimmer's products, 15 packings, their outputs in 32 and in 16 bits | 30 | 3.4e-3 |
| its attention, whole and in two parts, with a window and without | 6 | 1.4e-3 |
| NemoChonk-Nano's products, 8 packings | 24 | 8.8e-5 |
| its experts' two matrices | 14 | 1.6e-3 |
| Qwen4-35B-A3B's products in Q4_K, Q5_K and Q6_K and in BF16, and a mixer's output | 9 | 3.4e-3 |
| its experts' matrices in IQ4_XS and Q3_K | 4 | 1.1e-3 |
| what lays inputs out: to 16 bits, by tiles, out of RAM | 46 | the same bits |

Some read past the end of a test's short buffers, where the driver gives zeros; none wrote there.

**Registers.** A thread has 256. In Q8_0 and Q6_K a subgroup of these cards with 64 positions of Qwen4-35B-A3B's products needed more, and kept 16 to 128 bytes in memory. They have 32 positions there now, as before that day, and 212 registers. The first matrix of a NemoChonk-Nano expert in Q8_0 keeps 320 bytes in memory, as it did in release 0.1.33, and the emulator does not run such a kernel: two tests of 135 were left out.

**Not checked:** the speed; the kernels one after another in a whole prompt; Linux's driver.

## Muse Glimmer's written runs in 16 bits, as an RX 9000 card runs them (2027-01-01)

**Status:** On by default on these cards with Faster reading. Right numbers from the machine code of two drivers for an RX 9070, run by an emulator. No speed. No such card has run them.

Since 1 January Muse Glimmer's replies go over the matrix units ([how](glimmer.md#replies-in-16-bits)). On the RX 7000 cards each half of a subgroup of 32 threads has all numbers of a factor; an RX 9000 card splits them among 64 threads, four each. So the products and the attention's scores have a walk of their own there (`slabs/own/split.rs`, and the same kernel in two forms in `glimmer_kernels/attention/tree.rs`),
in which no thread reads or makes what it does not hold. The unit tests wrote each kernel out as such a card gets it, with its inputs, and what the RX 7900 GRE made of the same inputs with its own. The compilers of the drivers 32.0.32029.2010 and 32.0.32031.5009 built them for gfx1201, and the emulator ran all workgroups of a kernel, or the first, the middle and the last where there are more than 64.
Both times the same:

| kernels | how many | the farthest number |
|---|---:|---:|
| a written run's products, 14 packings cut in five ways | 70 | 2.4e-6 |
| its attention's scores and sums, with a window and without, lines and trees of guesses | 8 | 1.4e-3 |
| what adds these up, with the positions at both ends | 7 | the same bits |
| the other kernels of a written run, the draft model's among them, and a long prompt's | 116 | 3.4e-3 |

The number is the farthest of any from this card's, in shares of their usual size (the root mean square); the unit tests allow 4e-3 to 1e-2. One of the 116 fills a list in whatever order its threads come to it, and all its workgroups together left the same lists; one had nothing to write. The emulator had to learn seven instructions first, and was wrong in two that it knew: a 16-bit float from the upper half of a scalar register, and a move that exchanges neighbouring threads' numbers. Until then the kernels of the third line came out wrong.

**Registers and work.** All 464 kernels of a load of IQ3_XXS with its draft model and the 442 of IQ2_XS, for runs of 1, 4, 16 and 32 rows, were built too (`$E kernels $MODEL DIR --split --lengths 1,4,16,32 --head $DRAFT`). None keeps a value in memory for want of registers. The products take 39 to 58 of a thread's 256 for 16 rows and up to 82 for 32, the attention 95.
For 128 weights of a row and 16 positions a thread of IQ3_XXS's product has 76 vector instructions, 8 look-ups in its table and 8 products of the units. By these counts such a card would wait for its memory and not for the computing, as the RX 7900 GRE does. That is a reckoning, no measurement.

On the RX 7000 cards nothing changed: their kernels have the same instructions in the same order as before, all 176 that the two files' written runs have of these, and replies the same bits (`30fdce1181f59f48`).

**Not checked:** the speed, above all whether it is faster there than exact replies; the kernels one after another in a whole reply; Linux's driver. An engine that ends by itself before it has written a reply so is started again without it by the app.

## Muse Glimmer and the newer 16-bit reads on an RX 9070 XT under Linux (2027-01-01)

**Status:** measured on release 0.1.36 (db83894f), built from source, on the second PC of this page: RX 9070 XT 16 GB, Ryzen 9 5900X, 31 GB of DDR4, CachyOS (kernel 7.3.9-1), Mesa 26.3.2 (RADV). The desktop's programs held 3.8 to 4.0 GB of VRAM throughout,
so IQ3_XXS with its draft model had 1 or 2 of its 52 blocks in RAM at a context of 32,768; IQ2_XS had none. No run reset the GPU. Names as in [glimmer.md](glimmer.md#the-names-and-the-texts).

**The same bits.** The gate's 200 tokens print `cc5280acedfc20c4` and the picture's rows `ffb973fbaafbda69`, the reference PC's hashes, through Mesa's compiler. In 16 bits 40 tokens have one hash with 1 and with 15 guesses, `9887688c3c15b156`, with two blocks in RAM; it is not the RX 7900 GRE's `30fdce1181f59f48`.
A text of 16,383 positions (713 MB) was parked in 333 ms and back in 148, with one hash before and behind.

**Replies, exact against 16 bits.** 3,000 tokens behind the code prompt, `KEYHOLE_WRITE16=0|1 $E run $MODEL $F/glimmer-code-prompt.bin --tokens 3000 --ctx N --head $DRAFT --temperature 1 --seed 1`, in the order exact, 16, 16, exact; tokens a second:

| File, context | Blocks in RAM | Exact | 16 bits | |
|---|---:|---:|---:|---:|
| IQ3_XXS, 8,192 | 0 | 153.5, 152.8 | **257.4, 257.1** | +68% |
| IQ2_XS, 32,768 | 0 | 226.3, 226.1 | **330.9, 331.5** | +46% |
| IQ3_XXS, 32,768 | 2 exact, 1 in 16 bits | 83.0, 80.9 | 162.4, 162.1 | not like for like |

Each way wrote one text in all of its runs, IQ3_XXS at both contexts, and IQ2_XS the same text exactly and in 16 bits. Tokens a pass: 5.0 and 6.71 with IQ3_XXS, 6.74 and 7.98 with IQ2_XS.

**A run by its length**, by the card's clock behind 1,400 tokens, in ms (`KEYHOLE_WRITE16=0|1 $E passes $MODEL $F/glimmer-long-16k.bin --head $DRAFT --at 1400 --ways 1,2,4,8,12,16,32 --times 6`), all blocks in VRAM:

| | 1 | 2 | 4 | 8 | 12 | 16 | 32 | a guess |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| IQ3_XXS, exact | 19.49 | 19.93 | 20.75 | 24.07 | 32.37 | 42.84 | 120.90 | 5.18 |
| IQ3_XXS, 16 bits | 19.52 | 19.69 | 19.84 | 20.23 | 20.51 | 20.90 | 26.06 | 4.58 |
| IQ2_XS, exact | 16.87 | 17.30 | 18.14 | 21.87 | 28.83 | 35.51 | 89.85 | 4.81 |
| IQ2_XS, 16 bits | 17.96 | 18.14 | 18.20 | 18.26 | 18.61 | 18.90 | 25.85 | 4.38 |

With IQ3_XXS a run of one takes as long either way here, where the RX 7900 GRE takes 1.6 ms more in 16 bits. Behind 60,000 positions IQ2_XS takes 20.11 ms for 1 and 21.94 for 16 (`--deep 60000 --ctx 65536 --ways 1,16 --times 4`).

**Prompts.** `$E run $MODEL PROMPT --tokens 2 --head $DRAFT --ctx 32768`: exact, with `KEYHOLE_READ16=1 KEYHOLE_READ16_UNITS=0` (one byte) and with `KEYHOLE_READ16=1`; tokens a second, a run each:

| File | Tokens read | Exact | One byte | 16 bits |
|---|---:|---:|---:|---:|
| IQ2_XS, all in VRAM | 16,384 | 340 | 1,168 | **1,658** |
| | 1,200 | 352 | 1,201 | **1,572** |
| IQ3_XXS, 1 or 2 blocks in RAM | 16,384 | 221 | 1,157 | **1,607** |
| | 1,200 | 226 | 1,170 | **1,451** |

One byte is 3.4 times exact here, for 1.4 times on the RX 7900 GRE. Why was not looked into.

**How far off it is** (`KEYHOLE_READ16=1 $E close ...`, IQ3_XXS, a context of 32,768): a reply of 200 tokens behind 16,384 read in 16 bits has the exact read's likeliest token at 200 of 200, KL 5.27e-6 on average and 9.94e-5 at most. The last 2,048 tokens of `glimmer-long-16k.bin`, read and computed in 16 bits (`--own 2048 --writes --head $DRAFT`):
2,046 of 2,048, KL 2.60e-6 on average and 1.17e-3 at most, the text's own tokens 0.00003 +- 0.00005 nats cheaper. The second needed a change to run: 0.1.36 never frees a Muse Glimmer model, so the command's second load found 0.3 GB and ended. It was freed by hand for this (`ManuallyDrop::drop(&mut model.exec)` before the second load).

**NemoChonk-Nano's reads with inputs by tiles** (IQ3_XXS, `KEYHOLE_SPARE_GB=0.6 KEYHOLE_READ16=0|1 $E run $MN3 $F/nemo-warm-1200.bin $F/nemo-long-16k.bin --tokens 2 --ctx 32768 --ram-gb 9 --head $HN`, MN3 and HN the file and its head): 16,384 tokens at 1,056.5 and 1,051.8 tok/s exactly and at **2,352.5 and 2,354.6** in 16 bits, 2.2 times, in the order exact, 16, 16, exact, with the same 2 tokens behind them.
Only 9 GB of experts lay in RAM, less than the app takes, and a third of the picks came from the drive both ways, so these are no speeds of the app's.
By the app's Measure, with its own 20 GB of experts in RAM and Faster reading on, it writes at **117.3 tok/s** (2.28 tokens a pass) and reads the code prompt at **780.3**, the pieces of 300 at **369.7** and 16,384 tokens at **3,212.1**. Other programs held 4.0 GB of VRAM, so 3,769 experts lay there for the reference PC's 4,864.
The processor computes 25.2% of the picks of a written token from RAM, which takes 5.2 of its 7.7 ms; the card takes 2.0, and the drive gives 0.3% of the picks. The load left the PC 1.2 GB of free RAM. Measured once, without a tune.
Exactly, the gate of prompts read again (`again ... --ways 90,300,1100,2500 --times 2 --vram-gb 7`, here with `--ram-gb 9`) prints the reference PC's `3a86b0484ba4c9e9`. With `KEYHOLE_READ16=1` the 90 tokens, read exactly, keep their bits, and those of 300, 1,100 and 2,500 have other bits the second time. The gate is not meant for that switch; whether that is only an expert computed on the CPU one time and in 16 bits on the card the other was not looked into.

**Qwen4-35B-A3B's UD-IQ4_XS** with Faster reading, by the app's Measure: writes at 248.9 tok/s, reads the code prompt at 1,276.6, the pieces of 300 at 1,458.2 and 16,384 tokens at 2,603.0, with 4,833 experts in VRAM beside 4.0 GB of other programs.

**The unit tests**: of the library's 908, 7 are marked `#[ignore]`; 899 of the other 901 pass, and the 16 of `main.rs`. Two fail on this PC every time:

- `slabs::tests::one_weight_at_a_time`: 675 of 16,384 words of `fix 512` differ, all 675 in the sign of a zero alone. It is the way for cards without an instruction for four bytes, which this card does not take by itself.
- `nemo::commands::tests::a_long_run_in_steps`: `lockstep` asks for equal `Sizes`, and the card's have `aside` and `zeros` false where the twin's have them true. It ends before it computes anything, and says that the card holds 12 experts and the twin 12.

In one process the run does not end. The servers of the tests never end either and go past the 1,024 files that a program on Linux may have open, so some tests fail and others wait for good. Each `Gpu` opened on Linux also leaves its "vram held" thread, which reads every program's fdinfo once a second: 726 of them were counted. So the tests that failed or did not finish in one process were run in a process each.

**Not checked:** Windows; a desktop that leaves IQ3_XXS all of its room at 32,768; NemoChonk-Nano's gates against the reference, whose check files were not made here.

## The engine's kernels on other Radeon chips, by AMD's compiler (2026-12-24)

**Status:** Read from machine code, no speed. The RX 9070 XT's chip holds every kernel as the RX 7900 GRE's does. On the smaller chips (RX 7600,
Radeon 740M to 780M, 840M to 890M) one kernel of every written pass ran out of registers; it has a form that fits since
([the next section](#the-delta-rule-for-chips-with-fewer-registers-2026-12-24)).

A chip of this kind runs a kernel's threads in subgroups that stay in place until they are done, as many at once as its vector registers hold: 1,536 for
32 threads on Navi 31 and 32, on RDNA4 and on Strix Halo, 1,024 on the others. A workgroup has to fit a compute unit whole. So a kernel shaped for the first may have half of its
workgroups at once on the second, or not enough registers for one: then the compiler keeps values in memory (scratch), a store and a load for each.

The 262 kernels that a start of UD-IQ4_XS gives the driver on an RX 7900 GRE at the app's settings, a prompt of 1,354 tokens read and 200 written, were built by the
Radeon GPU Analyzer 2.15.1 (`rga -s vk-spv-offline -c CHIP -a STATISTICS.csv --comp KERNEL.spv`), 257 of them for all four:

| chip | cards | two workgroups or more a compute unit | one |
|---|---|---:|---:|
| gfx1100 | RX 7900 GRE to 7900 XTX | 248 | 9 |
| gfx1201 | RX 9070, 9070 XT | 248 | 9 |
| gfx1150 | Radeon 880M, 890M | 241 | 16 |
| gfx1103 | Radeon 740M, 760M, 780M | 241 | 16 |

**The one that runs out** is the delta rule of a written run (`k::delta_relay` and its like, 512 threads, thirty layers of forty): 184 registers where they are, and
128 with 208 bytes of scratch a thread on gfx1102 (RX 7600), gfx1103, gfx1150 and gfx1152. Its other two shapes, which `engine tune` tries, do not
help: with 8 groups of threads a column 64 registers and 144 to 160 bytes there, with 2 groups 256 and 352 to 368, on every chip. On the RX 7900 GRE
the compiler's 184 are the driver's own, as AMD's profiler shows them.

**The eight that fit twice on an RX 7900 GRE and once there** are all products of K-quant rows for many positions (`engine/src/kquant_many.rs`). None keeps anything in memory:

| kernel | shape | threads | registers a thread, gfx1100 and gfx1103 |
|---|---|---:|---|
| a prompt piece's experts by expert, gate and up in IQ4_XS (two kernels) | `16x1x512/w8/alt3` | 512 | 66, 66 |
| the same of a long piece (two) | `16x1x512/w8` | 512 | 66, 66 |
| a written run's experts by expert, gate and up in IQ4_XS (two) | `4x1x1024/w16/alt2` | 1,024 | 47, 33 |
| the linear attention's input in Q5_K, a run of 7 or 8 | `m8x1x512/w8/t` | 512 | 80, 80 |
| the same, a run of 3 or 4 | `m4x1x1024/w16/t` | 1,024 | 47, 41 |

The first four miss a second workgroup by two registers: 64 would fit it, and 66 are given as 72. The shapes to try on such a card are there already
(gate's at IQ4_XS, `KEYHOLE_CLEAR=0 KBENCH_SPV=FILE kbench isa xmany_iq4xs@2048@SHAPE ROWS=512 BLOCKS=8 AT=0`, then `rga` for gfx1103): `8x1x512/w8` takes 40 registers, three
workgroups a compute unit with 24 pairs in work where one of `16x1x512/w8` has 16, and `12x1x512/w8` 52, two workgroups with 24. The Radeon 890M's tunes
chose `8x1x512/w8` for gate and down by themselves ([its set](tune.md#the-radeon-890ms-built-in-set-2026-12-21)). On an RX 7600, a 740M or a 780M a tune looks for it, or
`KEYHOLE_KQ_MANY=gate=8x1x512/w8,down=8x1x512/w8` asks for it. Whether it is faster there was not measured.

**Not checked:** what it costs on such a card. Another compiler may do otherwise: Mesa's on Linux, where the 890M's and the 880M's tunes ran, is not this one.

## The delta rule for chips with fewer registers (2026-12-24)

**Status:** In use on Windows on Radeon chips from RDNA3 on with fewer than 1,536 vector registers a SIMD: the RX 7600, the Radeon 740M to 780M and 840M to 890M. The same bits.
Its speed on such a card is not known: none was at hand. `KEYHOLE_DELTA_FEW=0` turns it off there, `=1` on for any card. Mesa's compiler, whose cards do not take it, rounds the two forms otherwise: on an RX 9070 XT under Linux the unit test found other words ([issue #60](https://github.com/iTroy0/Keyhole/issues/60)), and runs with AMD's own compiler alone since.

A SIMD of those chips has 1,024 registers for 32 threads. A workgroup of 512 threads takes four subgroups of 64 on each SIMD of a compute unit, so AMD's compiler gives each thread 128
registers, and 64 to each of 1,024 threads. The walk of the delta rule's relay (`engine/src/qwen4_kernels/delta.rs`) took 184. Three things change in the new form, and no value:

- The 32 addresses of a thread's rows in the state stayed in registers for the whole walk, since they were written as (first row + row) x 128. Written as a constant from one address,
  each is part of its load or store. This alone took the present form from 184 to 154 registers on an RX 7900 GRE.
- A thread held its rows and the same rows decayed for the next position. The decayed row now goes over the row, in the thread's turn, as soon as the output's sum has taken it.
- With 8 threads a column q̂ is read from workgroup memory in the turn, not held.

Registers and bytes of scratch a thread, by the Radeon GPU Analyzer 2.15.1; gfx1102, gfx1103, gfx1150 and gfx1152 differ in none of these numbers:

| kernel | threads a column | the four small chips before | now | gfx1100 before | the new form there |
|---|---:|---|---|---|---|
| a written run's, with its convolution (`conv`) | 4 | 128 and **208** | 121 and 0 | 184 and 0 | 119 and 0 |
| the same, without it (`once`) | 4 | 128 and **288** | 120 and 0 | 183 and 0 | 119 and 0 |
| a prompt's short piece's (`relay`) | 4 | 128 and **272** | 116 and 0 | 182 and 0 | 119 and 0 |
| the positions kept, walked again (`replay`) | 4 | 128 and **16** | 78 and 0 | 140 and 0 | 78 and 0 |
| `conv`, `once`, `relay` | 8 | 64 and 144, 160, 160 | 61, 64, 55 and 0 | 96 and 16, 0, 0 | 59, 58, 56 and 0 |
| `conv`, `once`, `relay` | 2 | 256 and 352, 368, 368 | 222, 221, 217 and 0 | 256 and 368 | 231, 246, 243 and 0 |

`C="KEYS=16 VALUES=32 EPS=1e-6 SCALE=0.08838834613561631 ROW=12352 COPIES=2 SLOT_OF=17"`, then `KBENCH_SPV=FILE.spv kbench isa conv@4/few $C WINDOWS=17` (`once@8/few $C` and so on; without `/few` the
form as it was), then `rga -s vk-spv-offline -c gfx1102 -c gfx1103 -c gfx1150 -c gfx1152 -c gfx1100 -a STATISTICS.csv --comp FILE.spv`. The first needs no GPU. `conv@4` is byte for byte
the module that the engine gave the driver on an RX 7900 GRE before this change.

**The bits.** `kbench rewrites delta` on an RX 7900 GRE: every word of the output, of each copy of the state, of what a replay reads and of the convolution's window is the plain rule's, with 2, 4
and 8 threads a column, runs of 1 to 300 positions, and each number of positions kept walked again. The unit test `the_delta_rule_for_few_registers_has_its_words` holds a smaller case. In the engine, on the same card,
`KEYHOLE_DELTA_FEW=1 node check.mjs --again engine` printed every quick gate's hash as without it. Those gates run without the drafting head, so the kernels a run with drafts takes (`conv`, `replay`) are held by
`kbench` and the unit test alone.

**The price where the registers were enough,** an RX 7900 GRE (`kbench deltat 41 relay4 few4 relay8 few8 relay2 few2 each4`, us a layer, the median of 41; a second run gave the same to 0.4 us up to 16 positions):

| form | 1 position | 2 | 4 | 8 | 16 | 75 | 511 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4 threads a column, as it was | 8.6 | 11.4 | 13.3 | 17.6 | 28.3 | 108.8 | 694.0 |
| for few registers | 8.6 | 11.5 | 13.6 | 17.8 | 28.8 | 110.2 | 701.2 |
| 2 threads a column, as it was (in memory here too) | 16.8 | 23.1 | 27.0 | 37.3 | 62.0 | 246.2 | 1,607.6 |
| for few registers | 9.3 | 11.6 | 13.8 | 18.2 | 29.6 | 115.5 | 748.8 |
| a position at a time (`delta_relay_each`, 81 registers) | 8.6 | 14.0 | 20.0 | 32.4 | 57.7 | 243.2 | 1,625.8 |

So the new form costs up to 3% of the delta rule where nothing had to go to memory, and this card keeps the one it had. The rows with 2 threads show what memory costs a kernel of this kind on this
card: there the form that fits takes about half the time. The older form of a position at a time fits the small chips too (77 registers), and is slower from two positions on.

**Which cards take it.** The driver says how many registers a SIMD has (`VK_AMD_shader_core_properties`, `vgprsPerSimd`: 1,536 on an RX 7900 GRE), and `kbench registers` prints it with the choice.
The form is taken where the driver is AMD's own, the number is below 1,536, and the chip multiplies signed by unsigned bytes in one dot product, which AMD's chips do from RDNA3 on. RDNA2 has 1,024
registers too, and kept what it had then: this compiler's analyzer builds nothing for it. (An older one does, and since 2026-12-27 RDNA1 and RDNA2 take the form as well, without the question of the dot product: [an RX 6950 XT](#an-rx-6950-xt-rdna2-half-the-arithmetic-and-one-kernel-out-of-registers-2026-12-27).) Where a driver does not say, nothing changes. On Linux with Mesa's driver nothing changes either: its compiler is another
one, no kernel is known to run out there, and the one tune that kept shapes of a written run on a Radeon 890M with it (0.1.22, [its set](tune.md#the-radeon-890ms-built-in-set-2026-12-21)) had raced the form of 4 threads
against 2 and 8 and stayed with 4. A tune of a card that takes the new form drops an older entry for `delta`, since its kernels changed.

**Not checked:** the speed on any card that takes it, and that such a card's driver gives the numbers above; that an RDNA2 card's driver denies the dot product (if one did not, it would take this form, with
the same bits); Mesa's compiler. Of the kernels of that start one more has 16 bytes of scratch on the small chips, the one that finds old positions their places in VRAM (`qwen4_kernels/kvram.rs`, 1,024
threads); 41 have as many on gfx1201 alone, most of them far from their limit, so 16 bytes need not mean that registers ran out.

## An RX 6950 XT (RDNA2): half the arithmetic, and one kernel out of registers (2026-12-27)

**Status:** the card's speeds are its owner's, measured with the app ([issue #45](https://github.com/iTroy0/Keyhole/issues/45)); the rest was run on an RX 7900 GRE or read from machine code. Nothing here was measured on an RDNA2 card but those speeds.

UD-IQ4_XS on release 0.1.29, against the RX 7900 GRE's figures that the app compares with (0.1.26):

| | RX 6950 XT | RX 7900 GRE | times |
|---|---:|---:|---:|
| writing, tok/s | 155.2 | 308.9 | 2.0 |
| a tool's result, 1,200 tokens in pieces of 300 | 765.9 | 1,510.9 | 2.0 |
| a long read, 16,384 tokens | 859.8 | 2,082.9 | 2.4 |

The GPU is what it waits for: 83% of a written token's time, with 96.1% of the experts' picks served from VRAM.

**The matrix units are a small part of it.** The card has none that the engine's kernels fit, so its long reads go another way. The RX 7900 GRE read the same 16,384 tokens at 2,207.29 tok/s as it is, and at 1,876.93 in the way an RDNA2 card
takes (1,894.35 with `KEYHOLE_TURN=1`), one run each, in one sitting: 15% slower, and still 2.2 times the RX 6950 XT.

```
[KEYHOLE_MMA=0 KEYHOLE_TURN=0] KEYHOLE_TUNED=0 $E run $MUX $C4/warm-wiki-1200.bin $F/qwen-long-16k.bin --tokens 1 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8   # with the app's variables for UD-IQ4_XS
```

**The arithmetic is most of it.** By the published ratings the RX 6950 XT does 23.7 T operations a second in 32-bit floats and the RX 7900 GRE 46.0 T, with the same 576 GB/s of memory. The kernels' work is multiply-adds of 32-bit floats, and an RDNA3 chip does one for
64 threads in 0.92 to 0.98 cycles where the threads share an input ([measured](reading.md#what-an-operation-costs-and-the-cards-power)); an RDNA2 chip needs two cycles for any.

**One kernel runs out of registers.** Radeon GPU Analyzer 2.13 still builds for this chip (gfx1030; 2.15 does not). Of the 262 kernels of a start four keep values in memory there, and two of them are the delta rule of a written run, thirty layers of forty:

| the delta rule, 4 threads a column | gfx1030 as it is | in the form for few registers | gfx1100 as it is |
|---|---|---|---|
| `conv`, `once`, `relay`: registers and bytes of scratch a thread | 128 and **240** | 121, 120, 116 and 0 | 185, 181, 181 and 0 |
| `replay` | 128 and **16** | 76 and 0 | 139 and 0 |

So the form made for the RX 7600 fits RDNA2 too. The other RDNA2 chips (gfx1031, 1032, 1034, 1035) and RDNA1's (gfx1010, 1012: the RX 5000 cards) give the same numbers, but for `relay`'s 113 registers in the new form on RDNA1. Since this
section every chip of 1,024 registers a SIMD takes the form with AMD's own driver, by that number alone (`Registers::few` in `engine/src/gpu.rs`; release 0.1.29 asked for RDNA3 as well). The same bits: it is the form that such an RDNA3 chip takes since 0.1.27.
What it gives there is not measured: the delta rule is some 4% of the RX 7900 GRE's time for a written pass, so a few percent at best.

**Not checked:** any of it on an RDNA1 or RDNA2 card (that the driver says 1,024 is from [a published report](https://www.geeks3d.com/20210913/amd-radeon-software-adrenalin-21-9-1-vulkan-1-2-188-win11) of an RX 6800 XT on Windows); what a tune finds there; whether products in 8-bit whole numbers, of which such a chip adds four at once, would be faster than these.

## NemoChonk-Nano on cards that are not here (2026-12-26)

**Status:** Read from the kernels' texts, from AMD's compiler and from loads on the reference PC with VRAM left free. The model itself has run on no other card than the RX 7900 GRE.

`G` is a file of the model, `K` is `engine/target/release/kbench.exe`.

### RDNA4: no kernel indexes an array by a loop's counter

An RX 9070 XT's driver computes a function's array wrong where a loop's counter indexes it ([the fault](#what-the-driver-does-wrong-on-the-rx-9000-cards-2026-12-29)), and the engine
writes such loops out for it (`engine/src/unroll.rs`). A loop that breaks off, or whose count only the run knows, cannot be written out, nor was one for the sake of a vector until 2026-12-29. Four of this
model's kernels had one: the residual streams' reads and the routed experts' sum (`break`), the choice of the positions that the attention reads (the numbers of a vector, one by one) and the attention's
softmax (the same). The first two are in every pass. They now do the same without. A unit test (`precise::tests::no_kernel_indexes_an_array_by_a_loops_counter`) goes through every kernel of the model, in
every packing and in the shapes that a tune may name, and through those of its picture encoder, with their loops written out, and fails where one is left, also where a function indexes by a number that it is handed. What it lets pass is a decode step
that picks a number out of a word or a vec4 it has just read by the unit it is handed: Qwen4's steps do so too, and their tests passed on an RX 9070 XT.

With `KEYHOLE_UNROLL=1`, as on such a card, on the RX 7900 GRE:

- the kernels' card tests and whole passes beside their twins: the same bits (`nemo_kernels::`, `nemo::whole`, `nemo::tests::packed`);
- `verify` of GSQ-RCO IQ3_XXS, a token at a time, in runs of 8 and at once: all 1,288 picks, and the hash that the engine prints without it, `968cf8e459cd6fd1`.

Constant tables that the data index (the packings' grids) are not such a case: that driver gave the right numbers for UD-IQ4_XS's levels, which stood in one when the fault was found.

**What a driver takes to compile them.** `K nemo kernels G time fresh` compiles a file's kernels as if the driver had never seen them, on eight threads as a load does: IQ3_XXS's 416 in 11.6 s, and in 19.3 with their loops
written out, one of them up to 1.4 and 3.1 s. Before a block's input was one kernel for passes of up to four positions alone, its 365 took 40.3 s, one up to 9. A driver keeps what it compiled, so this is the first load of a file.

### Chips with fewer registers: none of the kernels runs out

The 595 different kernels of loads of UD-Q4_K_XL, GSQ-RCO IQ3_XXS and IQ2_XXS with the drafting head, by the Radeon GPU Analyzer 2.15.1 as in [the count of Qwen4's](#the-engines-kernels-on-other-radeon-chips-by-amds-compiler-2026-12-24):

| chip | cards | built | with values kept in memory | most registers a thread |
|---|---|---:|---:|---:|
| gfx1100 | RX 7900 GRE to 7900 XTX | 588 | 0 | 247 |
| gfx1102 | RX 7600 | 588 | 0 | 243 |
| gfx1201, loops written out | RX 9070, 9070 XT | 577 | 0 | 247 |

The others had not come out within 100 s, or their turn had not come: long runs' kernels on the first two, input products of a pass on the third. gfx1150 (Radeon 880M, 890M) gave gfx1102's numbers in the 328 that were built for it; gfx1101, 1103 and 1200 were not
built, being alike to 1100, 1102 and 1201 in what they hold.

A gfx1102 has as many threads of a kernel at once as a gfx1100 in 134 of 588, three quarters or more in 85 and half or more in the rest. In 180 one workgroup alone fits a compute unit.

179 of those are the products of runs of five positions and more in which a thread is a row for up to 16 of them (`Many`): 72 registers a thread, so a SIMD of the small chips holds 7 of their subgroups for the 8 that two workgroups
on a compute unit need. The last is the DeltaProduct's walk, 248 registers: one of its workgroups fits a compute unit there, where three fit two on a gfx1100; a dispatch has 24 of them, less than an RX 7600 has units. No kernel was
given another form: nothing is kept in memory, and `engine tune` races narrower shapes of the first.

The kernels that long runs got the same day (the DeltaProduct's walk and the attention for many positions, products of 32 positions a thread) were built for these chips by themselves, 13 of them for gfx1100, 1102 and 1201: none keeps
a value in memory, with 38 to 230 registers on a gfx1102. Later that day the streams' kernels and most products of runs were written anew: of IQ3_XXS's 175 kernels that no count had seen, 44 of different shapes were built for gfx1102 and gfx1201, with 156 registers at most (the
streams' 121). One keeps something in memory, 48 bytes a thread on gfx1201 alone: the product of 3,072 rows of 12,288 weights in Q8_0 for long runs, at 96 registers of the 256 that a thread may have.

```
K nemo kernels G dir=DIR                       # every kernel's SPIR-V, no GPU; KEYHOLE_UNROLL=1: as an RX 9070 XT gets them
rga -s vk-spv-offline -c gfx1102 -c gfx1150 -c gfx1100 -a STATISTICS.csv --isa ISA.txt --comp DIR/NUMBER.spv
```

### Integrated graphics: the GPU's part first

The memory of a Radeon 780M or 890M is the PC's RAM. The load took all of the driver's budget and then locked the RAM it was told, as if the two were apart. Now (`engine/src/nemo/open.rs`):

- the GPU takes at most what is free, less 3 GB, and what the BIOS set aside for it;
- RAM is locked for no more than the experts that this part has no lasting place for and 1 GB, and never for more than is free less 2 GB;
- the load says how the two share.

**Why the GPU's part first**, by reckoning. A written token of IQ3_XXS reads 2.64 GB of fixed weights and 280 experts of 2.28 MB, 3.28 GB. At the 89.6 GB/s of a Radeon 890M's memory that is 37 ms (27 tokens a second before any draft),
of IQ2_XXS 31 ms, of UD-Q4_K_XL 62, whichever processor reads. So an expert is no slower in one part than in the other, but one in the GPU's needs no hand-off to the processor and back.

On the RX 7900 GRE made to pass for such a GPU, at a context of 131,072 and with 21 GB asked for: 15.0 GB for the GPU and 9.8 locked beside them, 4,904 experts in VRAM and 4,191 in RAM, a reply written. With 1 GB of RAM for experts, as where
the GPU's part holds them all, IQ2_XXS loads and writes too. The part of the BIOS was added after that run and has not run on such a PC.

### Smaller and larger cards

Loads on the reference PC with so much VRAM left free that the rest is a smaller card's (`KEYHOLE_SPARE_GB=8.6`, `6.6`, `4.5`), 21 GB of RAM, a context of 131,072, the drafting head, a prompt of 1,060 tokens of a real session and 200
tokens written; one run each. Builds ran beside IQ3_XXS's, so its speeds may be low.

| as a card of | file | experts in VRAM at the load | and with the context full | read, tok/s | written, tok/s |
|---|---|---:|---:|---:|---:|
| 8 GB | GSQ-RCO IQ2_XXS | 2,619 | 959 | 702 | 112.7 |
| 8 GB | GSQ-RCO IQ3_XXS | 1,833 | 583 | 510 | 89.4 |
| 10 GB | GSQ-RCO IQ2_XXS | 3,736 | 2,067 | 768 | 124.0 |
| 10 GB | GSQ-RCO IQ3_XXS | 2,642 | 1,415 | 549 | 100.8 |
| 12 GB | GSQ-RCO IQ2_XXS | 4,909 | 3,232 | 829 | 135.3 |
| 12 GB | GSQ-RCO IQ3_XXS | 3,515 | 2,273 | 598 | 108.2 |

These cards compute as the reference PC's does: a real one of 8 GB has a smaller chip and is slower. At 262,144 positions IQ2_XXS does not load as on 8 GB, and says that it takes 9.21 GB beside the experts and to start with a shorter context; the longest that the card can load is named, or, where no context is short enough, a smaller file.

What other cards would hold, from the file's header alone, as a load reckons it (`K nemo holds G vram=7.7,24.4,32.6`; the loads above held within 35 experts of it), of 14,336 experts at the load and with the context full, at 131,072 positions:

| VRAM that the card gives | GSQ-RCO IQ2_XXS | GSQ-RCO IQ3_XXS | UD-Q4_K_XL |
|---|---|---|---|
| 7.7 GB (a card of 8) | 2,400 and 703 | 1,664 and 406 | does not load; 584 and 165 at 65,536 |
| 24.4 GB (of 24) | 11,534 and 9,936 | 8,561 and 7,325 | 5,363 and 4,531 |
| 32.6 GB (of 32 and more) | all, and 12,819 | 11,834 and 10,618 | 7,720 and 6,888 |

### The tune

`engine tune` covers the smaller files: it races each matrix in the packing it has, on IQ3_XXS another shape beat the default in 72 of 304 pairs of a matrix and a length of run, and every shape gave the bits of the twin. On the reference PC the search took 83 s and the verdict 125 with its load; it found
1.33% (± 0.07) of the GPU's time in writing and nothing certain in reading, less than the 2% for which a tune is kept. A tune belongs to a file's list of packings and sizes (`tune::signature`), so that of one file is not taken for another's.

**Not checked:** any of this on such a card: the bits and speeds of an RX 9070 XT, what Mesa's compiler makes of the kernels, an integrated GPU's load, a real card of 8, 10, 12 or 24 GB, a tune on a slower GPU, whose search ends after 240 s with the
largest matrices raced first.

## NemoChonk-Nano on Linux: a budget read too soon (an RX 7900 GRE, 2026-12-27)

**Status:** found, mended and measured by [theexitisnear](https://github.com/theexitisnear) on their PC, an RX 7900 GRE 16 GB with a Ryzen 7 9700X and 31 GB of RAM, kernel 7.4.0-6-cachyos, Mesa 26.3.3 (RADV) ([issue #46](https://github.com/iTroy0/Keyhole/issues/46),
[pull request #47](https://github.com/iTroy0/Keyhole/pull/47)). Run on the reference PC too, which has the same card under Windows.

A load of NemoChonk-Nano first makes as much VRAM as it will hold, to learn what the card really gives, and gives it back at once (`Gpu::vram_holding`). Then it reads the driver's budget again and sizes the experts by it. On Linux the budget still counted that
memory as taken: it read 0.62 GB, for 15.62 before the trial, and 0.6 GB is what a load leaves free. So it found no room for experts but where keys and values will go, and at 65,536 positions 1,381 were in VRAM, 6.22 GB used of 15.60. The budget was right again
0.20 s later. The trial now ends only when the budget counts its memory as free, but for 256 MiB, and after 2 s in any case: 5,363 experts at the same load, 14.87 GB used.

**Measure this PC** (`node app/bench.mjs`) with GSQ-RCO-IQ2_S, 32,768 positions and 20 GB of RAM for experts, on release 0.1.29 without and with the change:

| | without | with |
|---|---:|---:|
| experts in VRAM, of 14,336 | 1,022 | 5,383 |
| writing, tok/s | 82.5 | 177.1 |
| tokens a pass | 2.12 | 2.12 |
| reading the code prompt, 1,317 tokens | 459.3 | 1,112.4 |
| a tool's result, 1,197 tokens in pieces of 300 | 155.1 | 817.1 |
| a long read, 15,822 tokens | 1,298.6 | 1,305.5 |

A chat of 12 turns up to 60,371 tokens, at a context of 65,536, ran for 137 s without an error, with 14.89 GB used of 15.62 at its load.

Under Windows the budget counts the memory as free at once. Three loads of the same file on the reference PC did not wait, and had 5,787 to 5,798 experts in VRAM, where two without the change had 5,798 and 5,807; where the same engine had
run just before, each loaded in 9.3 s. The same 200 tokens came out, at 137.6 and 137.1 tok/s for 136.4 and 136.2, behind 6,579 tokens read at 1,625 and 1,636 for 1,623 and 1,626; the first run of all was slower, 103.1 and 1,470.

```
KEYHOLE_SPARE_GB=0.6 KEYHOLE_TIMES=1 $E run NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf engine/fixtures/nemo-warm-1200.bin PROMPT.bin --tokens 200 --ctx 32768 --ram-gb 20   # PROMPT.bin: 6,579 tokens of a real session
```

**Not checked:** a chat of more than a few minutes on Linux; other cards and other versions of Mesa there; a budget that shrinks in the midst of a load on Linux, where the load gives its experts' memory back, makes fewer and reads the budget as soon.
The Qwen models' loads make this trial only with `KEYHOLE_LEND`, which the app does not set.

### The same between the tries of a Qwen4-35B-A3B load (2026-12-29)

**Status:** reported by [@Sharkjpg](https://github.com/Sharkjpg) ([issue #70](https://github.com/iTroy0/Keyhole/issues/70)), the cause found by reading the code, mended, and not yet run on a card that shows it.

An RX 9070 XT 16 GB under Linux (Mesa 26.3.2, RADV), UD-IQ4_XS: at least five of some 160 loads ended with 1,450 to 2,177 experts in VRAM where the same command otherwise has 3,300 to 4,050, two of them on release 0.1.32. One of them said "0.27 s to make them in 8 tries" and "7.04 GB used of a budget of 13.42 GB". It read a prompt 30 to 40% slower.

A load of this model makes the buffers of its experts, reads the driver's budget, and where they are more than it leaves gives them back and makes smaller ones: two or three tries as a rule. The wait of the section above stands behind the first trial of the card alone, in both models' loads. Between these tries there was none. A budget that still counts the last try's 8 GB as taken is short by as much,
and the next try is made for what is left of it. Now a try begins once the budget leaves as much free as before the first, but for 256 MiB, and after 2 s in any case (`Gpu::vram_settles`). The load says so where it waited. NemoChonk-Nano's load has the same wait now where it makes the experts' memory again, for a budget that shrank meanwhile.

Under Windows the memory counts as free at once: two loads each of UD-IQ4_XS on the reference PC, without the change and with it, had 6,718 experts in VRAM in 2 tries of 0.57 to 0.59 s, and none waited.

## The GPU reset on Linux when the card fills during a pass (an RX 9070 XT, 2026-12-17 and 18)

**Status:** found and measured on one PC, an RX 9070 XT 16 GB with a Ryzen 9 5900X and 32 GB of DDR4 (the
second PC of [cards.md](#a-second-pc-rx-9070-xt-rdna4-and-ryzen-9-5900x-no-avx-512)), under CachyOS: kernel 7.3.9-1-cachyos, Mesa 26.3.2 (RADV GFX1201),
amdgpu's `lockup_timeout` 10000. The file is UD-IQ4_XS with the drafting head's 4-bit copy, as the app starts it
(`qwen4-35b-iq4xs`, KEYHOLE_SPARE_GB 0.6). The reset was reproduced on 2026-12-17. On 2026-12-18 it could not be
made to happen at all, by any engine, and what was measured that day is below as it came out.

### What happens

On 2026-12-17, while the code reply was written, the kernel reset the GPU's graphics ring many times:

```
amdgpu 0000:28:00.0: ring gfx_0.0.0 timeout, signaled seq=4321477, emitted seq=4321480
amdgpu 0000:28:00.0:  Process keyhole-engine pid 190437 thread keyhole-engine pid 190437
amdgpu 0000:28:00.0: Ring gfx_0.0.0 reset succeeded
```

The engine survived the reset but never wrote again. Its main thread spun at 100% of a core in
`Gpu::wait_for_gpu`, because the event it waits for was never set. In the app, `/health` then says busy forever.

`lab/linux-reset/vrampress.c` takes VRAM in 128 MB blocks beside a running engine and draws to it every 200 ms, so
amdgpu has to keep it resident. A desktop program behaves the same way. It is started 11 s into an engine `run`,
which is about the start of the reply. `lab/linux-reset/threadwatch.py` reads every engine thread's state and `wchan`
every 0.1 s. Every run that reset showed the same sequence:

1. The engine's main thread entered the kernel in a submission and slept in `drm_exec_lock_obj` for 10 s
   (96 samples in a row, 0.1 s apart).
2. vrampress's own submission was held for the same time ("a fill took 10.34 s"). It was making room by evicting
   one of the engine's buffers. The eviction holds that buffer's lock until the buffer is idle, which means until
   the engine's running GPU work ends.
3. That GPU work was waiting (`Gpu::wait_for_cpu`, `vkCmdWaitEvents`) for an event the main thread sets once its
   CPU experts are summed. The main thread could not get there, because it was waiting for the lock.
4. Nothing moved until amdgpu's 10 s lockup timeout reset the ring, and the engine's GPU work was lost with it.

So the engine's pass, where GPU work waits inside a submission for an event the CPU sets while the CPU submits
more, deadlocks against amdgpu's eviction. On Windows the memory manager moves the memory without this lock
([placement.md](placement.md#another-programs-gpu-memory-beside-the-engine-and-how-an-engine-ends) saw stalls there, not resets).

Three things filled the card on this PC:

- **Another program.** A browser opening a video takes about 1.2 GB.
- **A budget that counts other programs' memory as free.** Right after another program has filled the card, the
  desktop's programs hold part of their memory in RAM. VK_EXT_memory_budget counts that memory as free. A load at that
  moment read a budget of 16.82 to 17.10 GB instead of about 15.2, took the room, and was overcommitted once the
  desktop drew again.
- **The engine itself.** With KEYHOLE_VRAM_WATCH=8, VRAM grew by another 0.12 GB (checking runs made ahead up to 3
  positions) to 0.28 GB (up to 8) in a reply's first passes, as each new length of checking run allocated its
  command memory. Most of that allocation happened inside the mid-pass submission of a run made as it goes, which is
  the call that blocked above.

### The change

| what | where | switch |
|---|---|---|
| On Linux the VRAM budget is at most this process's use plus what is free once every program has its VRAM back: sysfs' `mem_info_vram_used` plus every other client's `amd-evicted-vram` (fdinfo, each `drm-client-id` once, the processes this user may read). It is counted at the device's opening, then once a second on a thread of its own, since reading another program's fdinfo takes that program's VM lock in amdgpu. | `gpu.rs`, `Held` | `KEYHOLE_VRAM_HELD=0`: the driver's budget alone |
| 0.4 GB is kept beside the spare for the engine's own growth, as the NVIDIA path already keeps 0.3. | `qwen4/open.rs` | `KEYHOLE_GROWTH_GB` |
| On Linux, checking runs of up to 8 positions have their commands made ahead (3 elsewhere), so no submission comes in the middle of a written pass with `--draft 8`. | `qwen4/encode.rs`, `made_runs` | `KEYHOLE_MADE_RUNS` |
| An event the GPU has not set for 30 s ends the engine with one line, through `stop::fatal` (`TIMEOUT`), where it spun forever. | `gpu.rs`, `wait_for_gpu` | `KEYHOLE_GPU_WAIT_S` (0: forever) |

None of these touches a kernel or a sum.

### The resets, before and after

On 2026-12-17, on upstream `f04169e` and this change on it (the same code but for `stop::fatal`, which upstream
added later), resets were counted in the kernel's log:

| test | upstream | this change |
|---|---|---|
| the code reply, 3,000 tokens, runs back to back, the desktop as it was (1.5 to 2.0 GB of other programs' VRAM) | 2 of 3 runs reset | 0 of 8 |
| beside vrampress taking 1.28 GB at the reply's start | 2 of 2 reset | 0 of 3, and 0 of 6 with the build before the growth room |
| vrampress taking 3 GB, KEYHOLE_SPARE_GB 0.4 | 4 of 10 reset (runs made ahead up to 3) | 1 of 12 (runs made ahead up to 8) |

On 2026-12-18 the same tests gave **no reset on any engine**: 16 runs back to back (8 of each build), 14 beside
1.28 to 2 GB (2 of them with release 0.1.19's own engine), 4 beside 3 GB at spare 0.4, and 4 beside 1.28 GB with the
desktop's live wallpaper running as on the 17th. The kernel, Mesa and boot were the same, and what differed is not known. So there is no
measurement of this rebased build stopping a reset that upstream's main still makes.

What 2026-12-18 did measure, with the code reply and the app's flags:

- **Written beside a light desktop, back to back, in turn** (`ABAB`, `BABA` twice): main 279.55 tok/s median
  (n = 7; one more run moved into RAM by amdgpu at 133.44), this change 275.31 (n = 8). That is 1.5% less, p = 0.028.
  The growth room costs about 300 experts of VRAM, and runs made ahead up to 8 do not win it all back here. On the
  17th the same change on `f04169e` wrote 281.2 against 277.0, but those were small samples.
- **Beside vrampress taking 1.28 GB, where main's load came right after another engine's run** (so the desktop's
  memory was still out of VRAM): main loaded against a budget of 17.10 GB, amdgpu moved 2.0 to 2.5 GB of it into RAM
  (GTT up to 3.42 GB, 12 to 16 us a VRAM expert for 1.7), and it wrote 73.07 and 84.77 tok/s. This change's budget
  counted that memory, and it wrote 212.28 and 209.61 in the same jobs.
- **Beside 2 GB in the same order**, main's budget read 14.48 and 15.08 GB with no move into GTT. It still wrote
  82.35 and 74.13, with the layers up to their picks at 4.2 to 4.7 ms a token on the GPU's clock (1.7 when nothing
  presses). This change wrote 179.42 and 188.82, with 1.3 ms there. Why main's dense part slowed is not known.
- **Where main's load found the desktop's memory back in VRAM** (a 15 to 20 s pause first), both wrote about the
  same beside 1.28 GB: main 201.38 and 200.37, this change 208.23 and 212.35. Release 0.1.19's engine wrote 206.47
  and 203.93.
- **Beside 3 GB at spare 0.4, and beside the live wallpaper**, this change wrote 3 to 10% less (132.6 and 134.9
  against 144.2 and 141.3; 174.1 and 167.5 against 179.3 and 188.3), as it held 0.6 to 0.9 GB fewer experts in VRAM.

### What this does not do

It makes the deadlock less likely by keeping the card from filling. It does not remove it. A program that takes more
VRAM than the engine leaves free can still evict the engine's buffer during a pass: 1 of 12 runs reset under that on
the 17th. Removing it would need the engine never to wait for a lock in the thread that sets events a submission
waits for (a submission thread of its own, and the copy engine's moves likewise). That change is not made here.

### The commands

```
cc -O2 -o vrampress lab/linux-reset/vrampress.c -lvulkan
# one engine run with 1.28 GB taken 11 s in, the engine's threads watched:
$E run $MUX engine/fixtures/qwen4-35b-warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --tokens 1500 --ctx 32768 \
    --ram-gb 16 --head $HEAD4Q --draft 8 &      # with the app's variables (app/engine/modes.mjs) and KEYHOLE_TIMES=1
./vrampress 1280 128 11 40 &
python -I lab/linux-reset/threadwatch.py $(pgrep -n -x keyhole-engine) threads.txt
journalctl -k --since "-2 min" | grep -E "ring .* timeout|Process keyhole"
```

Every run went through `rig.sh`, at most five a job. The builds were run in turn within each job.

## The CPU's kernels with AVX2: the same bits, 3 to 5% slower on the reference PC

**Status:** measured on 2026-12-05, one rig job at a time on the PC of `rig.json` (a Ryzen 7 7800X3D,
which has AVX-512), with the AVX2 path forced by `KEYHOLE_SIMD=avx2`. No processor without AVX-512
was tried: what the path gives on one (most Intel desktop processors, AMD's before Zen 4) is not
measured. No control was run.

Variables as in [README.md](README.md), and:

```
MQ4E=$MAIN/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002.gguf   # Qwen4-35B-A3B with its experts in IQ4_NL (results/writing.md)
HEADQ=$MAIN/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf                            # its head in 4 bits
HEAD=$MAIN/models/Qwen3.8-Flash-Next-GGUF/mtp-Qwen3.8-Flash-Next-Q4_0.gguf                   # Flash-Next's head
F=engine/fixtures
```

### What runs where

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

### Speed on the reference PC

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

**The engine, Flash-Next's default mode** (never waiting, with the head; `docs/benchmarks.md`'s command,
the code prompt, 250 tokens), one run each way in one rig job:

```
KEYHOLE_TIMES=1 [KEYHOLE_SIMD=avx2] $E run $MFLASH $WARMQ $F/qwen-code-prompt.bin --tokens 250 --ctx 32768 --ram-gb 24 --no-wait 0 --head $HEAD
```

| | written, tok/s | the prompt, tok/s | the CPU's experts, ms a token | us an expert | the GPU idle until the CPU's sums, ms a token |
|---|---|---|---|---|---|
| AVX-512 | 63.69 | 170.75 | 6.94 | 44.0 | 3.85 |
| AVX2 | 61.79 | 171.42 | 7.51 | 47.7 | 4.22 |

Both: 76 passes, 3.29 tokens a pass; the drive 5.25 and 5.14 GB/s.

## Linux on the RX 9070 XT: the gates, pictures and the app

**Status:** measured on 2026-12-12, one rig job at a time, on the second PC of
[cards.md](#a-second-pc-rx-9070-xt-rdna4-and-ryzen-9-5900x-no-avx-512) (RX 9070 XT, RDNA4, Ryzen 9 5900X without AVX-512, 31 GiB of RAM),
booted into CachyOS (kernel 7.3, Mesa's RADV), branch `linux-app` with the picture decoder of
`engine/src/qwen4_vision.rs`. The expert RAM was not locked in any run (RLIMIT_MEMLOCK 8 MiB). No
Windows run on this card was made to compare with, and no run on the reference PC (`rig.json`).

Variables as in [README.md](README.md), with `E=engine/target/release/keyhole-engine` and the lab
run by a venv in `results/cache/.venv` (torch 2.15.0+cpu, numpy 2.5.5, Python 3.14.10).

### What holds

- The engine on Linux agrees with the lab's f32 reference as on Windows: Flash-Next's gate all
  2,208 picks the same, KL −1.3e-10; UD-IQ4_XS's all 1,840, KL −3.0e-10, the same most likely token
  at 46 of 46. The tokenizer (329 of 329) and the chat format (27 of 27) are as recorded.
- **A step and a prompt's batch do not give the same bits here.** A step and short runs of 2 to 8
  give one hash; batches of 9 to 46 another, the same on every run. On the reference PC both give the
  one recorded hash. Every pick and the KL are the same either way: what differs is rounding.
- Pictures are seen on Linux, through the engine's API and through the app (section "Pictures").

### Pictures

Through the engine's API, `serve.sh qwen4-35b-iq4xs --port 8099 --ctx 8192` (`mmproj-F16.gguf`), one
picture a request, `temperature` 0: a PNG (`assets/screenshots/start.png`, 988 tokens), a JPEG of
320 x 240 (80) and a GIF of 377 x 177 (72) each described rightly; the vision part read in 0.74 s, the
first picture encoded in 1.02 s, each after in 0.12 s; VRAM at most 15.40 GB of a budget of 15.62.

Through the app: the release of `node app/release/pack-linux.mjs`, unpacked, its host driven by its own
API as its page drives it (`/api/app/start`, `/api/send` with `images` as the composer sends them,
`/api/app/stop`), mode `qwen4-35b-iq4xs`, a context of 32,768:

| Check | Result |
|---|---|
| the app says the model sees pictures (`status.sees`) | true |
| `assets/screenshots/chat.png` | "Keyhole (version 0.1.10) ... chatting with the Qwen4-35B-A3B model", 9.7 s |
| a JPEG of a remote control | "a black TV/set-top-box remote control ... on a light wooden desk", 1.4 s |
| a GIF of thread caches and a heap | "each thread has its own dedicated Thread Cache ... a single Central Heap", 1.6 s |
| "What is 2+2?" after them | "4" |
| the engine's log | 3 pictures, 1,140 of 3,245 tokens; the vision part read in 0.89 s |
| the Vision setting off: `status.sees`, a plain message, a picture | false; "4"; refused "this model does not see pictures" |
| a stop | 0.4 to 0.7 s, the engine's process gone |

The window itself (`./Keyhole`) opened on KDE Plasma (Wayland) and started its host; nothing was clicked
in it. The chat window sends every picture as a PNG it drew (`app/web/ui/composer.js`), so a JPEG
reaches the engine as PNG there and the `image` crate's JPEG decoder is not used.

The app's tests, `node app/tests/NAME.mjs`: `app`, `models`, `shell`, `skills`, `scratch` and
`claude-tools` passed; `host` failed where it runs `npm`, which this PC has not; `pane` failed on its
Windows paths (`C:\...` and drive letters, a test of Windows' paths); `page` and `app-page` need Edge or
Chrome, which this PC has not. The vision change touches no file under `app/`.
