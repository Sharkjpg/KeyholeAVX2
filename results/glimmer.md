# Muse Glimmer 1.5

A dense model of 28 billion weights on one card: how close the engine's numbers are to a reference, what a product and a run take, what a long context and a small card cost, and how a prompt is read. How the engine computes it is in
[docs/muse-glimmer.md](../docs/muse-glimmer.md), its pictures and their measurements in [docs/muse-glimmer-vision.md](../docs/muse-glimmer-vision.md), what did not pay in [docs/negative-results.md](../docs/negative-results.md#muse-glimmer).

## What holds now

Everything was measured from 30 December 2026 to 1 January 2027 on the reference PC (`rig.json`: an RX 7900 GRE of 16 GB, a Ryzen 7 7800X3D, 32 GB of RAM), a run each unless a line says otherwise. Written text is the likeliest token each time, but in the Benchmark tab's test, whose reply is drawn as the app draws one.

- The engine is 6.75e-7 (KL, on average) from a reference in 32-bit floats over 320 tokens, with the same likeliest token at all of them, though its products take their inputs as 16-bit whole numbers; with 32-bit floats it was 9.60e-7 ([the numbers](#the-numbers-against-the-reference)).
- In the Benchmark tab's test IQ3_XXS writes at 133.9 tok/s with its draft model and reads the long prompt at 379.4, with Faster reading, which rounds, at 1,088 on its matrix units and at 548 as a card without such units does it (the table below). A short program, the likeliest token each time, comes at 174.4, an explanation in prose at 89.1 and thinking with a function behind it at 127.6 ([written replies](#written-replies)).
- With Faster reading on, as the app starts it, replies are computed in 16 bits on the card's matrix units as well: the same test writes at 190.3 tok/s, seven other replies 20 to 59% faster than exactly, 1.43e-6 from the reference with the same likeliest token at all of the 320 ([replies in 16 bits](#replies-in-16-bits)). Everything else in this list is about exact replies.
- A run takes guesses side by side where the draft model is unsure, which changes no bit and brings 5 to 10% ([how](#guesses-side-by-side)).
- Behind 16,384 tokens read with Faster reading in 16 bits a reply of 200 tokens has the exact read's likeliest token at every place, with a KL of 9.3e-6; a text of 175,989 tokens gave the right answer to 48 of 48 questions about facts hidden in it ([prompts](#prompts-and-faster-reading)).
- IQ3_XXS takes 13.27 GB of VRAM with its draft model at a context of 32,768 and IQ2_XS 11.69, by Windows' count, and each further position 13,312 bytes ([the memory](#what-the-card-has-no-room-for)).
- What the card has no room for costs little in an old part of the context, 3.7 ms a run for 8,192 positions, and much in the model itself, 31 ms a run for each GB ([the same place](#what-the-card-has-no-room-for)).
- A conversation of 14,578 tokens is parked in 0.32 s and back in 0.12 ([parked and kept](#conversations-parked-and-kept)).
- Files of other makers run too: of 35 files in the 45 most downloaded repositories 34 are taken by their headers, and eleven were run here. From the 8-bit file's own output IQ3_XXS is 0.099 away on a code reply (KL), IQ2_XS 0.231, Meta's 4-bit file 0.043 and
  UD-Q5_K_M 0.004; of the uncensored copies GSQ-RCO-IQ3_XXS writes at 210 tok/s on the reference card and IQ2_M at 269 ([other makers' files](#other-makers-files)).
- The model and its draft model are loaded in 6.7 to 8 s, as the drive reads that day ([the load](#the-load)).
- Four other cards have run it ([their runs](benchmarks.md#muse-glimmer-15-30b)). With release 0.1.36 and Faster reading an RX 9070 XT writes at 257.6 tok/s and an RX 9070 at 235.3, over kernels that had run in an emulator alone ([cards that are not here](#on-radeon-cards-that-are-not-here)); the RX 9070 wrote at 156.8 in exact mode, for 134.7 here. A Radeon 780M, which has the PC's RAM for its memory, writes at 26.8 tok/s with release 0.1.35, in 16 bits as this card does, and keeps as many of the draft model's guesses: 6.12 tokens a pass for 6.21. A Radeon Vega Frontier Edition writes at 26.4 tok/s with release 0.1.35, where it wrote at 9.6 with 0.1.34: its products go without an instruction that the chip lacks ([what they do](#on-a-card-without-the-instruction-for-four-bytes)).

The Benchmark tab's test, in one sitting on 31 December (commit 20777252; [the commands](#written-replies)), in tokens a second:

| | IQ3_XXS | IQ2_XS |
|---|---:|---:|
| Writes 3,000 tokens of code, drawn | 133.9 | 182.9 |
| Its tokens a run, and a run's time | 5.04, 37.6 ms | 6.82, 37.3 ms |
| Reads the prompt before them, 1,354 tokens | 402 | 400 |
| Reads an article, 1,200 tokens in pieces of 300 | 400 | 399 |
| Reads a long prompt, 16,384 tokens | 379.4 | 378 |
| The same with Faster reading, in 16 bits on the matrix units (commit 5be52be6) | 1,088 | 1,083 |
| The same in one byte, as on a card without them | 548.4 | 540 |

And with the replies in 16 bits too, on 1 January, the release build of the next version beside the engine of release 0.1.34, in one sitting:

| | IQ3_XXS | 0.1.34 | IQ2_XS | 0.1.34 |
|---|---:|---:|---:|---:|
| Writes 3,000 tokens of code, drawn | 190.3 | 134.2 | 259.3 | 183.8 |
| Its tokens a run, and a run's time | 6.21, 32.6 ms | 5.03, 37.5 ms | 7.98, 30.8 ms | 6.82, 37.1 ms |
| Reads an article, 1,200 tokens in pieces of 300 | 1,084 | 992 | | |
| Reads a long prompt, 16,384 tokens | 1,128 | 1,085 | 1,126 | 1,082 |

IQ2_XS writes another text behind the same prompt, and one that is easier to guess: a run takes as long with either file.

## The names and the texts

```
E=engine/target/release/keyhole-engine.exe    KB=engine/target/release/kbench.exe
MUSE=$MAIN/models/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF
MODEL=$MUSE/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf    SMALL=$MUSE/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf
DRAFT=$MUSE/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf    F=engine/fixtures
```

The prompts are first turns in the model's chat format, as tokens (`$E tokens $MODEL @TEXT.txt OUT.bin`). These are not in the repository:

- **CODE.bin**, 188 tokens, effort low: "Write a complete Python script for a Snake game with pygame: a grid, a score, walls that kill, food that never spawns on the snake, and a restart key."
- **CHAT.bin**, 180 tokens, effort low: "Explain to a curious friend why the sky is blue but sunsets are red, and what would change on a planet with a thicker atmosphere."
- **THINK.bin**, 204 tokens, effort high: "A farmer has 17 sheep, all but 9 run away, then he buys twice as many as he has left and sells a third of all. How many sheep does he have? Then write a small Rust function that computes this for any starting numbers."
- **LONG.bin**, 14,579 tokens: three pages of this repository's documentation and a question about them.

The Benchmark tab's three are, in this model's tokens: `$F/glimmer-code-prompt.bin`, 1,354 tokens, a file of code and a task; `$F/glimmer-wiki-1200.bin`, the beginning of an article; `$F/glimmer-long-16k.bin`, 16,384 tokens of documentation.

## The numbers against the reference

**The reference against llama.cpp.** `lab/glimmer.py` is held to llama.cpp b13708's own program on the processor, on a small made-up model in F32 (8 blocks, a window of 16, 69 tokens; `lab/glimmer.py like`): KL 1.4e-10 on average, 1.1e-9 at most, the same likeliest token at 69 of 69, and
the largest difference 2.3e-4 of numbers up to 11.7.

**The engine against the reference.** The same 320 tokens, a prompt and the program behind it, on two engines: the one whose products still took 32-bit floats (commit f235b688) and the one whose products take whole numbers (419e4c5a and all since):

```
python -I lab/glimmer.py run $MODEL TOKENS.bin STATE SECONDS --logits all --tensors all      # 183 s in all
python -I lab/glimmer.py check STATE CHECK.bin
$E verify $MODEL CHECK.bin --ways 16,7
```

| The products' inputs | KL on average | At most | The same likeliest token |
|---|---:|---:|---:|
| 32-bit floats | 9.60e-7 | 1.43e-4 | 320 of 320 |
| 16-bit whole numbers | 6.75e-7 | 3.89e-5 | 320 of 320 |

With whole numbers the logits have one hash in runs of 16 and of 7, `0e401ab6f0b8d62a`. That it could be so was seen first in the reference itself, with every product's input rounded and nothing else changed: 3.06e-8 on average and 1.42e-7 at most over the first 32 of 69 tokens, where the engine in floats was 1.31e-7 and 8.9e-7 over all of them.

**Whatever lies where.** The logits behind LONG.bin have one hash with every position held by the card and with 16,384 of them (`--held 16384`, commit 3667342f), and 200 tokens written behind CODE.bin one hash with 0, 5 and 15 of the model's blocks in RAM:
`$E run $MODEL CODE.bin --tokens 200 --head $DRAFT --hash [--aside 5]`, `01fd15e78ed494e7` (c1c9ff59). The gate is of another prompt, `$F/glimmer-code-prompt.bin`, and prints `cc5280acedfc20c4`.

## A product

The largest matrices are 19,968 x 6,656 and the reverse, three to a block. In microseconds for a run of so many positions, with the products in floats as they were first built (`$KB tiles 3 counts=1,4,6,8`, commit 4d420ae8); "bytes" is what the matrix takes to be read at 540 GB/s:

| Matrix | 1 | 4 | 6 | 8 | bytes |
|---|---:|---:|---:|---:|---:|
| 19,968 x 6,656 in IQ3_XXS | 109 | 117 | 133 | 141 | 100 |
| in IQ3_S | 121 | 131 | 144 | 147 | 108 |
| in IQ2_S | 85 | 93 | 116 | 120 | 81 |
| in Q3_K | 119 | 129 | 143 | 151 | 108 |
| in Q2_K | 89 | 98 | 110 | 119 | 81 |
| in IQ4_XS | 134 | 142 | 156 | 164 | 131 |
| the output matrix, 202,048 x 6,656 in IQ4_XS | 1,326 | | 1,476 | 1,536 | 1,324 |

The product kernels that the engine had before took 139, 154 and 174 for the first line at 1, 4 and 8 positions.

**Why whole numbers.** From weights in the card's cache the first line's matrix takes 47 us at one position and 87 to 93 at eight: the computing alone is by then as long as the reading. A position costs one cycle a weight for 64 threads, and decoding a weight into a float some seven, as much as six positions.
With whole numbers nothing is decoded: a weight stays a signed byte. The card did 21 T multiply-adds a second in floats and 12.3 T operations that multiply four bytes each and add them (`$KB dots rate`, e748b133).

| 19,968 x 6,656 in IQ3_XXS's words, us (`DOTS_TOUCH=1 $KB dots 3 counts=4,8,12,16`) | 4 | 8 | 12 | 16 |
|---|---:|---:|---:|---:|
| floats | 108 | 124.4 | 162 to 165 | 197 to 211 |
| whole numbers | 104 | 120.5 | 139 to 145 | 178 |

**The card is at its power limit.** By the driver's sensors it runs a product for one position at 2,717 MHz and 265 W, for 8 at 2,313 MHz and 289 W, and the model while it writes at 2,224 MHz and 289 W. So arithmetic saved is time saved even where memory seems to be the limit.

**What a compiler made of it.** AMD's turned `n * 255u`, by which a code's signs become bytes, into a whole multiplication at four times the price of other operations. Without it, and with simpler bytes, a matrix in IQ1_M went from 223 us to 107 and one in IQ2_XS from 169 to 117 (419e4c5a).
The shift and the subtraction that took its place it turned back into the same multiplication in four packings, 32 of them in 128 weights by the driver's own machine code (`$KB isa FILE`). `((e ^ (n + 127)) ^ 127) + n`, a byte each, it leaves alone.

**Threads that stay together.** AMD's profiler had the card's vector units at work for 45% of a product of 32 positions, and each position's inputs asked for and waited for, 128 times in 128 weights. The inputs come through a scalar cache of 16 KB that several groups of threads share, and threads at different places of a row push each other's numbers out of it. So the 256 threads
of a group now meet at the head of every half-block, and four positions' sums are made side by side, so that one goes on while another waits for its last number. The sums and their order are the same. Of 20 shapes of a product (one to six positions side by side, with and without the meeting, one and two rows a thread) for nine packings and runs of 4 to 32, this one was the fastest or within
1% of it, but for two that have their own number of positions (`side_by_side` in `slabs.rs`). A matrix of 19,968 x 6,656 in microseconds, the engine before and after in turn (4c47c501 and 20777252, `$KB tiles 5 only=19968x6656 packings=.. counts=1,4,8,12,16,32`, the better of two each):

| | | 1 | 4 | 8 | 12 | 16 | 32 |
|---|---|---:|---:|---:|---:|---:|---:|
| IQ3_XXS | before | 99.6 | 103.1 | 120.0 | 138.2 | 163.9 | 320.9 |
| | after | 99.6 | 103.0 | 112.2 | 127.7 | 155.2 | 306.8 |
| IQ3_S | before | 113.2 | 121.9 | 135.4 | 161.3 | 186.1 | 361.4 |
| | after | 112.6 | 122.6 | 133.1 | 152.4 | 178.0 | 345.4 |
| IQ2_S | before | 83.6 | 90.5 | 115.2 | 152.5 | 186.5 | 366.9 |
| | after | 82.4 | 89.4 | 108.7 | 145.2 | 178.9 | 355.0 |
| IQ2_XXS | before | 70.7 | 83.0 | 105.6 | 134.8 | 164.4 | 316.9 |
| | after | 70.5 | 77.7 | 96.3 | 125.8 | 156.0 | 306.1 |
| Q2_K | before | 80.1 | 86.9 | 109.9 | 144.5 | 180.4 | 430.9 |
| | after | 81.0 | 86.7 | 105.8 | 138.6 | 172.4 | 369.5 |

It is worth 4 to 5% of a prompt and 1% of a written reply, whose runs are held up by the reading of the weights.

## Written replies

**The Benchmark tab's test** writes 3,000 tokens behind a prompt with a file of code, drawn at temperature 1 with seed 1, a text that has no end by then. Its numbers are [above](#what-holds-now). Of a run's 37.6 ms with IQ3_XXS the guess took 6.3 and the model 31.3. The same text came at 128.3 tok/s in 4.64 tokens a run before there were guesses side by side (cccc879e), and at 124.9 before the draft model took inputs of one byte (91b6802a).
With `$MODEL` or `$SMALL`:

```
$E run $MODEL $F/glimmer-code-prompt.bin --tokens 3000 --head $DRAFT --ctx 32768 --temperature 1 --seed 1
$E run $MODEL $F/glimmer-wiki-1200.bin --tokens 32 --batch 300 --head $DRAFT --ctx 32768
[KEYHOLE_READ16=1] $E run $MODEL $F/glimmer-long-16k.bin --tokens 2 --head $DRAFT --ctx 32768
```

**Shorter ones, the likeliest token each time**, stopped at their ends, and THINK.bin's, which has none by then, at 1,200 tokens (`$E run $MODEL CODE.bin --tokens 1200 --head $DRAFT --ctx 32768`, commit 20777252), and drawn at temperature 1 with seed 1, other texts:

| | Its tokens | Tokens a run | Tokens a second | Drawn: its tokens | a run | a second |
|---|---:|---:|---:|---:|---:|---:|
| CODE.bin | 1,108 | 6.88 | 174.4 | 1,200 | 5.79 | 152.3 |
| THINK.bin | 1,200 | 4.49 | 127.6 | 1,200 | 3.93 | 113.3 |
| CHAT.bin | 767 | 3.02 | 89.1 | 813 | 2.89 | 84.6 |

In the first a run with its guess took 39.5 ms.

## Guesses side by side

The draft model names 16 likely tokens for each place, and a run used to take the likeliest line of them. Now it takes a tree: where the draft model is unsure, the second and third likeliest tokens of a place stand beside the first, each with what is likely to follow it (`Pairs::walk` in `glimmer/head.rs`). Trees of guesses are known from SpecInfer and Medusa. What had to be found here is
how to run one without moving a bit of the reply.

**Why no bit moves.** Each row of a run has its keys and values in a place of its own behind the text, and a mask of a bit for each row says which of them it sees: those of its own line (`attention::lines`). The sums of the attention go over the positions one by one, and a position that a row does not see adds +0, which changes nothing. So a line's sums are those that it has alone. That
holds within a tile of 64 positions. Where a run's positions lie in two tiles, some one run in eight, its guesses are one line as before. The rows that turn out to be the text are then moved to their positions (`attention::settle`), where they are not there already. A test holds each line of a tree to its bits alone, on the card and on the processor, and the hash of the gate is the one it was
before, `cc5280acedfc20c4`. Behind LONG.bin's 14,579 tokens the logits of 150 written ones have one hash, `c5f6d77a13afc3d7`, with guesses and without a draft model, with the keys and values of all but the last 16,384 positions in RAM (`--held 16384`) and with three blocks there (`--aside 3`):
`$E run $MODEL LONG.bin --tokens 150 --ctx 32768 --hash [--head $DRAFT] [..]`.

**What to guess, and how much.** The next guess is always the likeliest of all that could come next, by how often the draft model was right when it was so sure: 77,447 places of seven replies (`RIGHT` in `glimmer/pace.rs`). Of what the first candidate leaves, the second and third get seven tenths by their shares, which did as well as a function fitted to those places. A run takes as many as pay.
These rules were found on a record of the draft model's candidates at every place of the seven replies, over which any rule can be tried in seconds, for a reply does not depend on its guesses. It promised 1.5 to 9.5%, 6% on average; the engine gave this, 600 tokens drawn at temperature 1, the engine before and after in turn (4c47c501 and 20777252) and the same text each time
(`$E run $MODEL TEXT.bin --tokens 600 --head $DRAFT --ctx 32768 --temperature 1 --seed 1`), the products' gain of 1% in it:

| | Tokens a run | A run with its guess | Tokens a second |
|---|---:|---:|---:|
| CHAT.bin | 2.97 for 2.56 | 34.0 ms for 32.0 | 87.2 for 80.0 |
| THINK.bin | 4.64 for 4.07 | 35.1 ms for 33.9 | 132.3 for 120.1 |
| the Benchmark tab's code | 3.00 for 2.67 | 35.0 ms for 32.8 | 85.5 for 81.6 |

What was tried beside it and brought nothing is in [docs/negative-results.md](../docs/negative-results.md#muse-glimmer).

## A written run

By the processor's clock a run of 2 positions takes 22.7 ms, of 4 24.5, of 6 26.7, of 8 28.9, of 12 35.0 and of 16 41.3 (`$E run $MODEL $F/glimmer-code-prompt.bin --tokens 250 --head $DRAFT --temperature 1 --drafts 1,3,5,7,11,15`, 7df2453d), and a guess of the draft model 5.9 for 8 rows and 7.1 for 16. Only some 0.6 ms of the two lie between card and processor. By the card's clock a run of 8 has 28.1 ms
(`$E passes $MODEL LONG.bin --at 1400 --ways 8`): 24.8 in the products, whose bytes alone take some 19, 1.8 in the attention at that depth, and 1.5 in everything else. A run of 12 was at 34.8 ms by the card before and one of 16 at 42.5 (2e50cfb6), in floats some 37 and 45.

What each step brought, in tokens a second over 1,200 tokens. **These numbers are too low for a reply, and compare with one another alone:** the program ends at token 1,108, and `run` went on behind it, where the model writes one end mark a run, 92 of them.

| | CODE.bin | CHAT.bin | THINK.bin |
|---|---:|---:|---:|
| 7 guesses in every run | 112.7 | 74.0 | 109.2 |
| as many as pay, by how sure the draft model is and what runs take (bf9dde1f) | 124.0 | 79.6 | 111.5 |
| products on whole numbers (3c5b9216) | 125.1 | 81.8 | 114.8 |
| the gate's product beside the attention, the next run's commands recorded while the card works (d1d87ff8) | 129.2 | not run again | not run again |
| the draft model on inputs of 16 bits, a sitting of its own | 128.2 | 83.5 | not run |
| and on inputs of one byte, the same sitting (4be7bc5d) | 130.8 | 85.4 | not run |

The guesses change no text. Before the last step a guess took 7.08 ms, and 6.36 with it, and as many guesses were right: 945 for 945 on CODE.bin, 764 for 762 on CHAT.bin. The draft model may round where the main model may not, for it only guesses. 
Without the draft model, 63 tokens behind a prompt with a picture were written at 44.1 tok/s, 22.7 ms each, and at 106.5 with it, the same tokens ([the command](../docs/muse-glimmer-vision.md#how-it-is-checked)).

## Replies in 16 bits

With `KEYHOLE_READ16=1` (or `KEYHOLE_WRITE16=1` alone; `KEYHOLE_WRITE16=0`: exactly) a written run goes over the card's matrix units, as long prompts do. How is in [docs/muse-glimmer.md](../docs/muse-glimmer.md#9-faster-reading-and-writing). Measured on 1 January 2027 with release builds.

**Seven questions through the server**, as the app asks them, the likeliest token each time, 600 tokens or to the reply's end: release 0.1.34 and then this engine, in one sitting, both started with `KEYHOLE_READ16=1`. The script with the questions is not in the repository.

| | 0.1.34: tokens a run | tokens a second | now: tokens a run | tokens a second | |
|---|---:|---:|---:|---:|---:|
| a snake game | 6.45 | 164.5 | 7.62 | 237.1 | +44% |
| a cache in Python | 8.21 | 195.8 | 9.14 | 284.8 | +45% |
| thinking, then code | 5.75 | 153.5 | 6.93 | 207.1 | +35% |
| a maths problem | 6.77 | 175.6 | 7.90 | 244.7 | +39% |
| an explanation | 3.11 | 88.9 | 3.82 | 118.7 | +34% |
| an essay | 2.78 | 81.1 | 3.12 | 97.2 | +20% |
| rows of JSON | 15.62 | 308.9 | 15.87 | 492.3 | +59% |

A run with its guess took 32.0 to 33.4 ms in each of them, for 34.3 to 50.6. The prompts of the record, exactly and in 16 bits by the same engine (`KEYHOLE_WRITE16=0` and `1`, `$E run $MODEL CODE.bin --tokens 1108 --head $DRAFT --ctx 32768`; 1,200 tokens of THINK.bin, 767 of CHAT.bin):

| | Exact: tokens a run | tokens a second | 16 bits: tokens a run | tokens a second | |
|---|---:|---:|---:|---:|---:|
| CODE.bin | 6.92 | 177.7 | 8.45 | 263.0 | +48% |
| THINK.bin | 4.52 | 129.7 | 5.53 | 172.1 | +33% |
| CHAT.bin | 3.06 | 90.8 | 3.65 | 113.7 | +25% |

**A run by its length**, by the card's clock, behind 1,400 tokens, in ms (`KEYHOLE_WRITE16=0|1 $E passes $MODEL $F/glimmer-long-16k.bin --head $DRAFT --at 1400 --ways 1,2,4,8,12,16,32 --times 6`):

| | 1 | 2 | 4 | 8 | 12 | 16 | 32 | a guess |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| exact | 21.93 | 22.55 | 24.17 | 28.07 | 34.03 | 41.75 | 75.11 | 6.40 |
| 16 bits | 23.52 | 23.74 | 24.06 | 24.56 | 25.26 | 25.19 | 33.20 | 5.30 |

The weights' 9.9 GB take 18 ms of it at 540 GB/s. A run of one or two is slower so, for the units work on 16 positions whether there are as many or not: without a draft model replies stay exact. And as 16 cost no more than 8, every guess of the draft model is run: with as many as pay, as in exact mode, seven replies came 4.5% slower than with all of them.
Behind 14,000 tokens a run of 16 takes some 26.2 ms, behind 30,000 26.9, behind 60,000 28.8 (`--deep N`).

**The matrix of 19,968 x 6,656 in IQ3_XXS** for 16 positions takes 111 us (`$KB tiles 5 only=19968x6656 packings=IQ3_XXS counts=16 own=1x4x2x1`) where its bytes take 100 and the exact product 155.

**How far off it is.** Against the 32-bit reference, over the same 320 tokens as [above](#the-numbers-against-the-reference), `KEYHOLE_WRITE16=1 $E verify $MODEL CHECK.bin --head $DRAFT --ways 1,7,16,32`:

| | KL on average | At most | The same likeliest token |
|---|---:|---:|---:|
| exact mode | 6.75e-7 | 3.89e-5 | 320 of 320 |
| products in 32-bit floats | 9.60e-7 | 1.43e-4 | 320 of 320 |
| 16-bit floats on the matrix units | 1.43e-6 | 1.51e-5 | 320 of 320 |

Behind a long prompt, all of it as the app has it: the first 14,336 tokens of `glimmer-long-16k.bin` read in 16 bits and its last 2,048, documentation and code that the model did not write, computed in 16 bits, against both exactly (`$E close $MODEL $F/glimmer-long-16k.bin --own 2048 --writes --head $DRAFT --ctx 32768`): a KL of 1.12e-5 on average and 1.41e-3 at most, the same likeliest token at 2,044 of 2,048,
and the text's own tokens cost 1.7789 nats each exactly and 0.00020 +- 0.00012 more so. Most of that distance is the prompt's: behind 16,384 tokens in 16 bits exact replies are [9.28e-6](#how-far-off-it-is) off.

The 24 made-up facts of [below](#how-far-off-it-is), this time in 132,103 tokens of the manual, with the answers written in 16 bits too: 48 of 48 right, the first answer after 143.0 s. No tasks were scored.

**One text on one card.** The logits have one hash in runs of 1, 7, 16 and 32 (`9b9d2e46d256a026` of the 320 tokens). `KEYHOLE_READ16=1 $E run $MODEL $F/glimmer-code-prompt.bin --tokens 40 --head $DRAFT --ctx 32768 --hash --drafts 1,15` prints `30fdce1181f59f48` twice, and once more with `--aside 6`, six blocks of the model in RAM. With `KEYHOLE_WRITE16=1` alone 24 tokens behind `glimmer-long-16k.bin`
have the hash `fd60ce9a1ee93b92` with all keys and values on the card and with all but the last 16,384 positions in RAM (`--held 16384`). With a long prompt read in 16 bits that last pair differs, in release 0.1.34 as well: there the older part in RAM is added up in other pieces. It took one more step to get there than in exact mode: at first a row's last bit depended on what stood behind it in the run, for the units
add 16 products at a time and one that is nothing counts in their rounding.

**On the RX 9000 cards** the products and the attention's scores have kernels of their own, for their units hold a matrix's numbers in another order. Built by two of AMD's drivers for an RX 9070 they give right numbers in an emulator ([cards.md](cards.md#muse-glimmers-written-runs-in-16-bits-as-an-rx-9000-card-runs-them-2027-01-01)).

**Not checked:** any card but the RX 7900 GRE. The RX 7000 cards and the Radeon 780M, 880M and 890M have the same units, and the load asks the card whether they work as the kernels need it; where not, replies stay exact. How fast an RX 9000 card writes so, and whether that is faster than exactly. Linux.

## The attention in a long text

Since commit dc7c5b1b one kernel does the scores and the sums of the values at every depth, in pieces of 8,192 positions: 59 to 69 us a piece for a run of 8 rows, where two kernels took 45 and 60 and a third added their pieces. Behind 60,000 positions a run of 8 takes 37.3 ms for 41.8
(`$E passes $MODEL CODE.bin --deep 60000 --ways 8`).

## What the card has no room for

**What it takes**, by Windows' count of the engine's VRAM behind a prompt of 2,430 tokens and its reply, with the draft model: IQ3_XXS 13.40 GB at a context of 32,768, IQ2_XS 11.82 there and 13.14 at 131,072. Since the draft model's ten matrices of 16 bits are rounded to 8 at the load (6249ed40) it is 0.13 less, 13.27 and 11.69 behind another prompt. Without the draft model it was 1.93 GB less. The first picture takes 0.22 GB.

**A context longer than the card holds** (3667342f). The 13 blocks that see all positions keep the keys and values of the last ones on the card and those of all in RAM. How many the card holds is what other programs leave: at a context of 262,144 between 130,000 and 170,000 here, 131,072 beside some 1.5 GB of them. Each piece of 8,192 that a run reads in RAM adds 3.7 ms to it. Since commit 4be7bc5d a load leaves 0.6 GB of the card to other programs where it holds all of the model and more than 32,768 positions, and not 0.3: some 22,000 positions fewer.

**Blocks of the model in RAM** (c1c9ff59). The card reads their matrices over its link for every run, some 31 ms a run for each GB on PCIe 4.0 x16. The first 400 tokens behind CODE.bin by IQ3_XXS, `$E run $MODEL CODE.bin --tokens 400 --head $DRAFT --aside N`:

| Blocks in RAM | Tokens a second | A run |
|---:|---:|---:|
| 0 | 129 | |
| 5 | 69.5 | 66.7 ms |
| 15 | 36.1 | 127.1 ms |

The first 500 tokens by IQ2_XS on the same card, told to take no more VRAM than so much, `$E run $SMALL CODE.bin --ctx 65536 --tokens 500 --head $DRAFT --room GB`:

| VRAM | Blocks in RAM | The prompt read | Written |
|---:|---:|---:|---:|
| as much as it wants | 0 | 374 tok/s | 130.3 tok/s |
| 11.2 GB | 5, 0.78 GB | 243 tok/s | 74.2 tok/s |
| 7.1 GB | 29, 4.83 GB | 83.5 tok/s | 24.3 tok/s |

These are not a smaller card's speeds: the arithmetic and the memory are still the RX 7900 GRE's.

**Windows' count, not the driver's.** The load goes by what every program holds of the card by Windows' count. The driver's own budget left 0.8 GB too much (16.29 GB beside 1.2 GB of other programs', where a load of 15.9 found no room).

## Other makers' files

2 January 2027. What there is beside ISTA-DASLab's two files, which of it runs, how right it is computed, how far it is from the 8-bit file and how fast it is. The files in the app's list are in
[docs/muse-glimmer.md](../docs/muse-glimmer.md#2-the-files) with their hashes.

**Which are taken.** The headers of 35 files of the model's 45 most downloaded repositories, each given to the engine as a file of its full length with nothing behind the header (`$E inspect FILE --json`): 34 are taken. Refused is NVIDIA's NVFP4 file, by the tensor and its type;
so is the first Muse Glimmer of August 2026, which is another model. What the 34 have beside the packings of ISTA-DASLab's files: matrices in Q5_K, Q6_K, Q4_0, Q5_0, Q5_1 and IQ4_NL, an embedding in Q4_K or Q8_0, and the output matrix in any of these.

**How right they are computed.** Each against `lab/glimmer.py` on the same file, in 32-bit floats, over 69 tokens: `python -I lab/glimmer.py run FILE TOKENS.bin STATE 3000 --logits all --tensors all`, `check STATE CHECK.bin`, `$E verify FILE CHECK.bin --ways 1,16`.
Runs of 1 and of 16 tokens gave one hash for each file, and the likeliest token was the reference's at all 69 places:

| File | Its packings | KL on average |
|---|---|---:|
| UD-IQ2_XXS, unsloth's | IQ2_XXS, IQ2_S, IQ1_M, Q5_K and others | 1.47e-7 |
| Uncensored-IQ3_XXS, AtomicChat's | IQ3_XXS, IQ3_S, Q5_K, IQ2_S, Q4_K | 2.06e-7 |
| INT4-Q4_K, Meta's | Q4_K | 1.80e-7 |
| GSQ-RCO-IQ3_S, ISTA-DASLab's | IQ1_S to Q4_K, Q8_0, BF16 | 1.10e-7 |

**How far they are from the 8-bit file.** unsloth's Q8_0 wrote the likeliest 200 tokens behind `$F/glimmer-code-prompt.bin`, and each other file computed the same 200: `$E close Q8_0.gguf $F/glimmer-code-prompt.bin --tokens 200 --rows KEPT.bin --with FILE`, where KEPT.bin keeps what the 8-bit file computed for the next call. Everything exact. On this PC 27 of the 8-bit file's 52
blocks lay in RAM, 14 GB:

| File | GB | KL on average | At most | The same likeliest token |
|---|---:|---:|---:|---:|
| UD-Q5_K_M | 19.2 | 0.0036 | 0.08 | 196 of 200 |
| INT4-Q4_K | 15.7 | 0.0430 | 1.58 | 188 of 200 |
| GSQ-RCO-IQ3_XXS | 12.6 | 0.0995 | 1.25 | 180 of 200 |
| GSQ-RCO-IQ2_XS | 11.0 | 0.2307 | 9.61 | 171 of 200 |

AtomicChat gives KLs of its own for its files, over WikiText-2 and from the model in BF16: 0.0899 for IQ3_XXS, 0.1752 for IQ2_M and 0.0253 for Q4_K_M. ISTA-DASLab gives scores, the share of the full model's over its benchmarks: 99.7% for IQ3_XXS, 98.8 for IQ3_S, 98.1 for IQ2_S and
95.9 for IQ2_XS. GSQ-RCO-IQ3_S is larger than IQ3_XXS and has the lower score, so it is not in the app's list.

**How fast they are.** The Benchmark tab's test, a reply of 3,000 tokens drawn as the app draws one, and its long prompt of 16,384 tokens, with the original's draft model: `KEYHOLE_SAMPLING=model $E run FILE $F/glimmer-code-prompt.bin --tokens 3000 --ctx 32768 --head $DRAFT --temperature 1 --seed 1`, and the
same with `KEYHOLE_READ16=1 KEYHOLE_WRITE16=1` for Faster reading. Tokens a second, and the tokens of a run:

| File | Writes exactly | With Faster reading | Reads exactly | With Faster reading |
|---|---:|---:|---:|---:|
| Uncensored-GSQ-RCO-IQ3_XXS | 169.9 (6.70 a run) | 210.4 (6.91) | 388 | 1,117 |
| Uncensored-IQ3_XXS | 142.3 (5.53) | 187.9 (6.37) | 412 | 1,100 |
| Uncensored-IQ2_M | 179.1 (7.42) | 268.9 (8.73) | 368 | 1,111 |
| INT4-Q4_K, 2.7 GB of it in RAM | 41.3 (6.03) | 53.1 (7.35) | 185 | 816 |
| GSQ-RCO-IQ3_XXS in the same sitting | 134.3 (5.06) | 194.8 (6.41) | 386 | |

Each file writes a text of its own, and how well the draft model guesses it makes most of the difference: a run takes 37.7 to 41.4 ms exactly with every file that lies whole in VRAM, and 32.5 to 33.9 with Faster reading. The draft model was made for the original, and guesses the uncensored
copies' texts as well as the original's. Two of the replies came to their end before 3,000 tokens: Uncensored-GSQ-RCO-IQ3_XXS's after 2,739, and Uncensored-IQ2_M's after 2,471 and 2,173.

**What lies in RAM costs the most.** The first 400 tokens of that reply by two files for larger cards, exactly and with Faster reading: Uncensored-Q4_K_M, 3.9 GB of it in RAM, at 20.2 and 22.9 tok/s; UD-Q5_K_M, 5.9 GB there, at 15.1 and 19.1. A run took 178 and 255 ms, for 32 of a file that lies whole in VRAM.
Q8_0 does not start here with the draft model at a context of 32,768. 16.1 GB of it would lie in RAM, and Windows lets a card have half the PC's, 16 GB; the app says so before a download ("needs 1 GB more RAM"). At 8,192 without the draft model it starts, as above.

Not checked: how well any of them answers. That the uncensored copies do not refuse, and how much they lose by it, are their makers' figures.

## Conversations parked and kept

A text of 14,578 positions is 689 MB, most of it the last positions of the 39 blocks with a window. It went into RAM in 0.32 s and came back in 0.12, with the same bits behind it (`$E park $MODEL LONG.bin OTHER.bin`, 5254de1b). With `KEYHOLE_PARK=1 $E serve $MODEL --head $DRAFT` and two conversations asked in turns, the first was back in 0.09 s by the server's log, where reading it took 8.8.

Kept on the drive (`KEYHOLE_SAVED`) a text leaves the same bits too: `$E park $MODEL LONG.bin OTHER.bin --drive --ctx 32768 --held 16384 --head $DRAFT` makes a kept chat's files of the 14,578 positions in memory, 332 MB in 0.12 s, and takes them back in 0.09. The drive's own time comes to that and was not taken. The last positions of the windowed blocks are kept
for the text's end alone, some 124 MB, so a chat goes on from there and not from an earlier place. With 13,312 bytes for each position of the other 13 blocks 100,000 tokens come to some 1.5 GB.

Through the app with **Keep long chats ready** on (31 December): 12,660 tokens of a chat were read in 35.5 s. After a stop of the engine and a new start the chat's 13,234 tokens were back in 0.10 s, and the 23 new ones took 0.50 s. The chat takes 0.30 GB on the drive. The replies were not compared there; the bits are, by `park ... --drive` above.

## Prompts, and Faster reading

With the switch, which the app has on unless it is switched off, a long prompt is rounded on its way through the model. AMD's RX 7000 and RX 9000 cards and the Radeon 780M, 880M and 890M round to 16-bit floats and compute on their matrix units; every other card rounds the products' inputs to one byte. `KEYHOLE_READ16_UNITS=0` has the byte on all.

`KEYHOLE_READ16=1 $E run $MODEL $F/glimmer-long-16k.bin --tokens 2 --head $DRAFT --ctx 32768` (and `glimmer-wiki-1200.bin`; without the variable: exact), tokens a second (of release 0.1.34; on 1 January 2027 the matrix units read the long prompt at 1,128 with IQ3_XXS and 1,126 with IQ2_XS, for the next run's commands are now made while the card works on the last, and the last block computes
nothing but its keys and values):

| | Tokens read | Exact | One byte | 16 bits, matrix units | |
|---|---:|---:|---:|---:|---:|
| IQ3_XXS | 16,384 | 379 | 548 | 1,088 | 2.9 times exact |
| | 1,200 | 404 | | 1,078 | 2.7 times |
| IQ2_XS | 16,384 | 378 | 540 | 1,083 | 2.9 times |
| | 1,200 | | | 1,076 | |

Deeper in a conversation each token has more to look back on. `$E passes $MODEL LONG.bin --deep N --rounded` times runs behind N tokens: 320 tokens behind 8,000 go in at 1,129 tokens a second, behind 60,000 at 909, and behind 200,000, of which the card held 66,000 and RAM the rest, at 617.
In exact mode a run of 32 there takes 215 ms (149 tokens a second); while each of its rows fetched the old part from RAM for itself it took 1,367.

### On the matrix units

A run has 320 tokens there on an RX 7900 GRE, ten times what the other kernels take, so that a weight is made ready once for many tokens.

- **The products** (`slabs/units.rs`). A weight becomes the 16-bit float nearest to it, and so does an input; the units add their products into 32-bit floats. `$KB tiles 2 counts=512 units=64x2x1,...` on 19,968 x 6,656 in IQ3_XXS: 35.5 T multiply-adds a second, where the byte's kernel makes 22. Three things that AMD's units want were found on the way:
  - They work in subgroups of 32 threads as well as of 64, at the same rate (49 to 50 T with nothing else to do), and then a thread holds half as many numbers, so more of them fit the registers.
  - Inputs that lie one token behind the other make 16 threads ask for 16 cache lines. Laid out by tiles of 16 tokens, IQ3_S went from 33 to 39.8 T at 256 tokens.
  - Then the card's power is the limit: 290 W, at which it runs at 2,205 MHz with real numbers and at 2,670 with zeros. So a trial that leaves zeros in the factors measures the clock.
- **The attention** (`glimmer_kernels/attention/units.rs`). Queries against keys and the values' sums are products of matrices too, once the exponentials stand between them as 16-bit floats, relative to the greatest score so far. Behind 60,000 tokens it takes 69 ms of a run of 320, 33 T; the exact kernel makes 8.2.
  Its groups of threads each go over all positions, two of them fit a compute unit, and the card has 80 units: so 256 tokens take as long as 320, and 512 gain nothing (882, 910, 897, 921 and 890 tokens a second for runs of 256, 320, 384, 448 and 512 behind 60,000). Other cards get the run that fills their units.
- **The older part of a long context, which lies in RAM**, is brought to the card once for a whole run.

### In one byte

Each run of 32 tokens has its products' inputs rounded to one byte in place of two, so that the greatest of each 32 of them becomes 127 (`slabs/coarse.rs`). A product for 32 positions then takes 224.5 us in IQ2_S, 192.5 in IQ3_XXS and 220.5 in IQ3_S, where the exact one takes 192, 170 and 191 for 16
(`$KB tiles 3 rounded deep=1 packings=IQ2_S,IQ3_XXS,IQ3_S counts=32`). In three sittings 14,579 tokens went in 51, 50 and 45% faster than exactly.

**Runs of 128, and fewer inputs asked for ahead** (2027-01-01, issue 137). `$E run $MODEL PROMPT.bin --head $DRAFT --ctx 32768 --hash` with `KEYHOLE_READ16=1`, IQ3_XXS, before and after in tokens a second:

| Card | Prompt | Before | After | |
|---|---:|---:|---:|---:|
| RX 6800 XT | 1,354 tokens | 297 | 364 | +23% |
| RX 6800 XT | 1,200 tokens | 298 | 364 | +22% |
| RX 6800 XT | 16,384 tokens | 276 | 334 | +21% |
| RX 6800 XT, `--held 16384` | 16,384 tokens | 266 | 330 | +24% |
| RX 9070 XT, `KEYHOLE_READ16_UNITS=0`, `--ctx 8192` | 1,354 tokens | 734 | 920 | +25% |

The RX 6800 XT was held at about 1,190 MHz, where it took 112 to 127 W; both cards ran on Linux with Mesa's driver. The hash of the logits behind each prompt is the same before and after. On the RX 9070 XT's matrix units nothing changed: 1,690 tokens a second for 1,685.

- **The inputs asked for ahead.** A product's kernel asked for a word of each of the 64 lines of its inputs at once. Mesa's compiler had no scalar registers for so many, and moved about 100 of them out and back. With four of the lines IQ3_XXS takes 379 us for 423. AMD's own compiler moves none of them out (Radeon GPU Analyzer 2.13, gfx1030), so on Windows this part may bring nothing. (It costs there, and Windows keeps all 64: below.)
- **Runs of 128.** The kernel still has 32 positions a group, and four of its groups now read the same weights: 12.9 T weights a second of IQ3_XXS for 11.2 with 32, and 13.2 with 256. The attention goes over 32 rows at a time as before. A run is submitted in four parts, so that none keeps the card longer than a run of 32 did.
- **The price** is about 300 MiB more of the card's memory: 12,697 MiB at most for 12,392.

**On Windows, by an RX 7900 GRE without its matrix units** (2027-01-02; driver 32.0.32031.5009; the same command with `KEYHOLE_READ16_UNITS=0 KEYHOLE_WRITE16=0` beside `KEYHOLE_READ16=1`, and tokens written behind the prompt). The hash and the draft model's guesses are the same in all three, `5f7d7e515c7fca26` behind the first with 200 tokens written, and with `--held 16384` `aae957eef9976ee5` behind the second with 8.

| Prompt | Before | Runs of 128 | The same, and 4 lines of inputs ahead |
|---|---:|---:|---:|
| 1,354 tokens | 608.6 | 704.6 | 692.5 |
| 16,384 tokens | 565.8 | 634.8 | 627.5 |

The smaller request for inputs is slower with AMD's own compiler. A product of 19,968 x 6,656 for 32 positions takes 189.6 and 187.5 us with all 64 lines asked for and 213.3 and 217.4 with four, in IQ3_XXS; in IQ2_S 222.8 and 222.1 for 259.3 and 259.0 (`$KB tiles 3 rounded deep=1 packings=IQ3_XXS,IQ2_S counts=32`). Built for the RX 6800 XT's chip (Radeon GPU Analyzer 2.13.0, gfx1030) the
kernel has 230 scalar loads with all lines asked for and 290 with four, and nothing is moved into memory either way. So the engine asks for all of them on Windows, as before, and for four elsewhere.

**Where the card is nearly full** a load takes runs of 128 only if they cost no block its place: with 13.8 GB for it the model above reads by 128, with 13.45 by 32 with every block on the card, where the 300 MiB more would have put one into RAM and every reply would have waited for it (`--room GB`).

**Not checked:** an RX 6000 card on Windows; cards without the instruction for four bytes; an integrated GPU.

### How far off it is

`$E close $MODEL LONG.bin --ctx 32768 --tokens 200` writes 200 tokens behind the text read exactly, and computes the same tokens, exactly, behind the text read with rounding:

| Behind | KL on average | At most | The same likeliest token |
|---|---:|---:|---:|
| 16,384 tokens in 16 bits | 9.28e-6 | 3.85e-4 | 200 of 200 |
| 14,579 tokens in 16 bits | 1.95e-5 | 3.74e-4 | 200 of 200 |
| 14,579 tokens in one byte | 1.79e-3 | 4.66e-2 | 197 of 200 |
| 188 tokens, of which 160 in one byte | 1.86e-5 | 3.2e-4 | 198 of 200 |

In the reference, with every input of a pass rounded to a byte so and nothing exact behind it, the KL over 128 tokens is 2.27e-3, 1.8e-2 at most, and the likeliest token the same at 124. With a power of two as the scale of each 32 inputs in place of their greatest it was 4.46e-3 and 121.

**A long text read so.** 24 made-up facts ("the access code of the AMBER vault is ...") were hidden evenly in 175,989 tokens of an editor's manual, a longer text than the card held of it, and each was asked for twice, by its name and by its code, through `KEYHOLE_READ16=1 $E serve $MODEL --ctx 262144 --head $DRAFT`. 48 of 48 answers were right in 16 bits, and in one byte.
The first answer came after 212.8 s in 16 bits, 827 tokens a second on the whole and 980 over the first 73,000; in one byte after 565.7. The script with the questions is not in the repository. No tasks were scored.

**Not checked:** any card but the RX 7900 GRE. The kernels are written for the RX 9000's order of a matrix's numbers too. What AMD's compiler makes of them for an RX 9070 gives right numbers in an emulator ([cards.md](cards.md#the-newer-kernels-of-a-read-in-16-bits-as-an-rx-9000-card-runs-them-2026-12-31)); nobody has run them there.

## The load

IQ3_XXS with its draft model is loaded in 6.7 s for 13.1 before, without it in 5.5 for 10.5 (`$E run $MODEL CODE.bin --tokens 2 [--head $DRAFT]`, commit 631def3a against the one before). The files are read past the system's cache, laid out anew and sent to the card side by side, where one waited for the other.

**The kernels** that runs will want are made meanwhile, on other threads (4be7bc5d). The driver keeps each that it has made, so what this saves is the first start after an update of the driver or of the engine's name: there the 188 tokens of CODE.bin were read in 0.50 s for 3.72, and load, prompt and 300 tokens took 15.4 s for 22.2 in all. Later starts took 11.4 s for 11.9.

## Claude Code

Claude Code was given one small task with IQ3_XXS at a context of 65,536 (`KEYHOLE_CTX=65536 bash code.sh muse-glimmer-gsq-iq3xxs -p TASK`): a module of statistics, four unit tests for it, and to run them. It took three kinds of tools. Both files were right and the tests passed, 81 s with the load. Replies that call tools came at 179 to 217 tok/s, one of 473 tokens at 125.
Each new turn, of 100 to 280 tokens, was read in 0.3 to 0.8 s, and everything before it was kept.

## On a card without the instruction for four bytes

**Status:** Measured on the RX 7900 GRE with its instruction left out (`KEYHOLE_DOTS=0`), 1 January 2027, and counted for an RX 5700 by AMD's compiler. In release 0.1.35, with which a Radeon Vega Frontier Edition writes 2.75 times as fast as with 0.1.34 ([issue #88](https://github.com/iTroy0/Keyhole/issues/88)).

A Radeon Vega Frontier Edition of 16 GB ran release 0.1.34 ([issue #88](https://github.com/iTroy0/Keyhole/issues/88#issuecomment-8267320006)). It wrote the Benchmark tab's reply at 9.6 tok/s and read its long prompt at 30.3, with the whole model in its memory: 399 ms for a written run, without the drafts. Its driver offers the product of four signed bytes with four,
but the chip has no instruction for it, so the driver writes ordinary ones in its place, and the kernels are little else than that product. The RX 5000 chips have none either.

On a card whose driver says so the products now take one weight at a time, in 32-bit floats (`engine/src/slabs/singles.rs`). What goes in is the same whole numbers, kept as floats, and no more products are added up at once than stay below 2^24, where a float still holds every whole number: eight of IQ3_XXS's and IQ2_XS's, a whole group of 32 of Q4_K's, which the draft model
is in. So every sum is what it was, and every bit. A card whose driver does not offer the product at all runs the model too now; the start ended with an error there.

The same build on the RX 7900 GRE, IQ3_XXS with its draft model, 200 tokens of the code prompt, two runs each in turn:

| | one weight at a time | the card's instruction |
|---|---:|---:|
| Writes, exactly | 77.3 and 78.7 tok/s | 101.0 and 103.2 |
| A written run, without the drafts | 40.1 and 40.2 ms | 32.6 and 31.8 |
| Reads the prompt of 1,354 tokens exactly | 235.9 and 235.3 tok/s | 410.3 and 410.1 |
| The same in one byte, as a card without matrix units does with Faster reading | 296.2 and 295.9 tok/s | 608.6 and 607.6 |

Both ways print the exact gate's hash, `cc5280acedfc20c4`, and with the prompt in one byte `5f7d7e515c7fca26`. A unit test (`one_weight_at_a_time`) holds three packings' kernels to their twins and to the other way's sums, and another (`a_float_holds_the_sums`) the bound of 2^24 for all fifteen.

Two other ways lost, in a test build: in whole numbers a written run took 51.9 ms for 40.6, and 103.6 where the kernel put each input together from its two bytes. And a workgroup takes 16 positions of a prompt and not 32, whose inputs fill the card's scalar cache: 291 tok/s for 188.

**What AMD's compiler makes of it for an RX 5700** (Radeon GPU Analyzer 2.13.0, gfx1010), a product of 19,968 x 6,656 weights in IQ3_XXS and one of the draft model's, and the same with the instruction that the chip has not:

| | vector instructions | before | bytes of code | before |
|---|---:|---:|---:|---:|
| IQ3_XXS, a written run of 8 | 3,167 | 6,674 | 20,600 | 68,576 |
| IQ3_XXS, a prompt in one byte, as many products | 5,093 | 6,689 | 31,700 | 83,260 |
| Q4_K, 4,096 x 6,656, a written run of 8 | 1,478 | 3,407 | 10,620 | 33,616 |

```
[KEYHOLE_DOTS=0] $E run $MODEL $F/glimmer-code-prompt.bin --tokens 200 --head $DRAFT --ctx 32768 --hash
[KEYHOLE_DOTS=0] KEYHOLE_READ16=1 KEYHOLE_READ16_UNITS=0 KEYHOLE_WRITE16=0 $E run ...        # the prompt in one byte
KEYHOLE_DOTS=0 $E kernels $MODEL DIR --lengths 8,32 --head $DRAFT                            # no GPU
rga -s vk-spv-offline -c gfx1010 -a STATISTICS.csv --isa ISA.txt --comp DIR/kNUMBER.spv
```

**On a card that needs it**: the Radeon Vega Frontier Edition of [issue #88](https://github.com/iTroy0/Keyhole/issues/88) (16 GB, driver 31.0.21927.6001, Core i5-9600K, 16 GB of RAM, Windows 10), by the Benchmark tab with each release, GSQ-RCO-IQ3_XXS, all 52 blocks in its memory, prompts in 8 bits but for the one before the reply:

| | 0.1.34 | 0.1.35 |
|---|---:|---:|
| The reply of 3,000 tokens, tok/s | 9.6 | **26.4** |
| Tokens a pass | 4.42 | 4.61 |
| The code prompt, 1,354 tokens, tok/s | 31.1 | **61.0** |
| Pieces of 300, tok/s | 30.0 | **60.0** |
| 16,384 tokens, tok/s | 30.3 | **57.8** |

A written run takes 139 ms there without the drafts, for 399 before, and the drafts 35. The graphics chip is still all that limits it.

**Not checked:** an RX 5000 card.

## On Radeon cards that are not here

**Status:** Read from machine code, and run in an emulator. No speed. None of these cards has run the model.

**RX 9000: this card's bits.** The unit tests wrote out the 147 kernels that they run (9c693c42), with what each was given and what the RX 7900 GRE left. The compilers of two of AMD's Windows drivers, 32.0.32029.2010 and 32.0.32031.5009, built them for an RX 9070 (gfx1201), and the emulator that
[results/cards.md](cards.md#what-the-driver-does-wrong-on-the-rx-9000-cards-2026-12-29) describes ran the first, the middle and the last workgroup of each, 392 in all, once with the code of either. Both times 390 left this card's bits, 27 of which had nothing to write. The other two are of the kernel that fills a list in whatever order its threads come to it, and all its workgroups together left the
same lists. None of the kernels puts anything on a stack, so the fault of the older driver that is described there has nothing to hit.

**Registers.** AMD's Radeon GPU Analyzer 2.13.0 built the 230 kernels of runs of 8, 16 and 32 positions and of the draft model (`$E kernels $MODEL DIR --lengths 8,16,32 --head $DRAFT`, 20777252) for gfx1030 (RX 6800 to 6950 XT), gfx1102 (RX 7600), gfx1150 (Radeon 880M and 890M) and gfx1201 (RX 9070 and 9070 XT), and for this card's gfx1100.
None keeps a value in memory for want of registers. The most that a thread takes is 168 of 256, on gfx1201 and here, in the products for 16 positions; 154 on gfx1030 and 153 on the other two. For gfx1032 (RX 6600) the 221 kernels of a day before were built, 154 at the most too.

```
$E kernels $MODEL DIR --head $DRAFT --lengths 8,16,32          # every kernel's SPIR-V, no GPU (a80707b9)
rga -s vk-spv-offline -c gfx1102 -c gfx1150 -c gfx1201 -a STATISTICS.csv --isa ISA.txt --comp DIR/kNUMBER.spv
```

**The operation for four bytes.** The products live on one instruction that multiplies four signed bytes and adds them up. On the RX 6000 chips it is there: a product of 4,096 x 6,656 weights in IQ3_XXS for 8 positions has 512 of them among 781 vector instructions, and among 782 on the RX 7900 GRE's. RX 5000 (gfx1010) has none, and 2,048 multiplications and 992 additions
stand in for the 512: it would work there, and more slowly. For Vega AMD's compiler no longer builds. (Since 1 January such a card takes [another way](#on-a-card-without-the-instruction-for-four-bytes).)

**Not checked:** the speed; the kernels one after another in a whole run, which only a card shows; Linux's driver, whose compiler is another.

## Not measured

- Another card, and Linux.
- The bits of a text longer than the card would hold by itself. The hashes above are of 14,579 tokens with the card told to hold less; the text of 175,989 was judged by its answers.
- IQ2_XS against a reference of its own.
- How good the model is at tasks, in either file, read exactly or not.
