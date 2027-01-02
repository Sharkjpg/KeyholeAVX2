# Muse Glimmer 1.5 30B on the engine

Muse Glimmer 1.5 30B is a model by Meta with 28 billion weights. It has no experts: every token needs every weight but the embedding's, so
the model belongs on the graphics card whole. It is an architecture of its own (`muse-glimmer`) and has a path of its own through the engine: `engine/src/glimmer.rs`
with `glimmer/`, its products in `engine/src/slabs.rs` and its other kernels in `engine/src/glimmer_kernels.rs`. This page writes the model down as the engine computes it, says what
"exact" means for it, where everything lies and how it is checked. It has one mode, exact, and reads long prompts and writes replies with fewer bits unless that is switched off
([section 9](#9-faster-reading-and-writing)).

- [1. The model and its licence](#1-the-model-and-its-licence)
- [2. The files](#2-the-files)
- [3. A token from start to end](#3-a-token-from-start-to-end)
- [4. The products](#4-the-products)
- [5. The attention](#5-the-attention)
- [6. The draft model](#6-the-draft-model)
- [7. What exact means here](#7-what-exact-means-here)
- [8. Where everything lies](#8-where-everything-lies)
- [9. Faster reading and writing](#9-faster-reading-and-writing)
- [10. The chat format and the tokenizer](#10-the-chat-format-and-the-tokenizer)
- [11. How it is checked](#11-how-it-is-checked)
- [12. What it does not do](#12-what-it-does-not-do)
- [13. Not checked](#13-not-checked)

How it sees pictures has a page of its own, [muse-glimmer-vision.md](muse-glimmer-vision.md). The measurements behind the numbers here, with their commands, are in
[results/glimmer.md](../results/glimmer.md); all are of the reference PC's RX 7900 GRE of 16 GB. `E` is `engine/target/release/keyhole-engine.exe`, `MUSE` the folder with the model's
files, `MODEL` `$MUSE/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` and `DRAFT` `$MUSE/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf`.

## 1. The model and its licence

The makers' model is `meta-models/Muse-Glimmer-1.5-30B`. Its licence is Apache 2.0, by the header of each of the files below.

| | |
|---|---|
| blocks | 52, of width 6,656 |
| their attention | 32 heads of queries, 2 of keys and values, 128 numbers each; 39 blocks see the last 2,048 positions, and blocks 3, 7, 11, ... 51 all of them |
| their feed-forward parts | 19,968 hidden numbers |
| vocabulary | 202,048 |
| context, by the header | 1,048,576 positions, all of which the engine takes |

In the engine's code a **block** is one of the 52, and a **run** what goes through the model at once, 1 to 32 positions.

## 2. The files

The first four are ISTA-DASLab's, `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF` at revision `910b6e20c9764098ef08b708df2e2be98a3c8394`. The draft model and the vision file go with every other
file here and may be left out: with the draft model the text is the same and comes faster, and with the vision file the model sees pictures.

| File | Bytes | SHA-256 |
|---|---:|---|
| `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` | 12,627,774,976 | `744d7b43e7b256047920671588dc3e6ad6fb23b99f5cc68e512cfc856c620762` |
| `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf` | 10,989,277,440 | `06ad2611f6118d314d478f52d9b99bc74e58e6185b6f7fe923e3d97ce81f9484` |
| `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf`, the draft model | 1,883,988,992 | `0293c28e24edb27727b0609e0bcf26a19dc1b9b3d19bdf5f34274e08a0be1745` |
| `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf`, the vision file | 2,055,298,080 | `8934867026bc5c3a34ae42a2fc56b122c30c4e3e8c6724c3ec5ab598371dc107` |

**Which one.** IQ3_XXS, 3.0 bits a weight, is for a card of 16 GB or more, which holds all of it with the draft model and a context of 131,072. IQ2_XS, 2.5 bits, is for cards of 12 and 8 GB, where less of it
lies in RAM ([section 8](#8-where-everything-lies)). The bits leave out the embedding, 2.69 GB of either file in BF16, which stays on the drive. A search gave each other tensor a
packing of its own: the matrices of keys and values are in Q8_0, the others from IQ1_S to Q4_K in the one file, to Q3_K in the other, and the output matrix is in IQ4_XS and in Q3_K.

**The model in larger files.** For a card with more room, and for whoever wants to lose less:

| File | Bytes | Its matrices | SHA-256 |
|---|---:|---|---|
| `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, by Meta | 15,686,273,440 | Q4_K | `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91` |
| `Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf`, by unsloth | 19,194,299,168 | Q5_K, some Q6_K and Q4_K | `522167651d54599f1531eff28071d08617be6128256eb2079afae07f0662f349` |
| `Muse-Glimmer-1.5-30B-Q8_0.gguf`, by unsloth | 29,612,982,336 | Q8_0 | `3ecb6a111c87cd1ebf51898b2f5472d2d4faeb639ca9dfa058d34fac19a3e77f` |

Meta's is in `meta-models/Muse-Glimmer-1.5-30B-GGUF` at revision `916bf4e6737f6e99751310a7d4c569f21da516aa` and was trained with its rounding in mind; unsloth's are in
`unsloth/Muse-Glimmer-1.5-30B-GGUF` at `3fd47b689ebdc2e160b537717cae869a85e1811a`.

**Uncensored copies.** Two makers took a direction of refusal out of the weights, so that the model answers where the original refuses:

| File | Bytes | Its matrices | SHA-256 |
|---|---:|---|---|
| `Muse-Glimmer-1.5-30B-Uncensored-IQ3_XXS.gguf` | 11,142,406,592 | IQ3_XXS and IQ3_S, some Q5_K, IQ2_S and Q4_K | `ea4ebcef8c4090f1680733495f98aff51dd2eb3728f2d6b9b34c7a1b1d3e81d9` |
| `Muse-Glimmer-1.5-30B-Uncensored-IQ2_M.gguf` | 9,845,178,816 | IQ2_S and IQ3_S, some Q5_K and Q4_K | `f1dd056f021fe6d74ecbfc1b24e27e4bc7d48213cb9dc6bbc40565bc11d188c6` |
| `Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf` | 16,935,316,192 | Q4_K, some Q6_K | `8550cacbb313e343263de526873a3b2300da712b92e7600be4e3b1301c7381a3` |
| `Muse-Glimmer-1.5-30B-GSQ-RCO-CHiPS-Abliterated-IQ3_XXS.gguf` | 12,627,774,976 | as in GSQ-RCO-IQ3_XXS | `961ce9e42b80121d9f0889cfbec3fb326eeb12f9aedbcbc0e4e938cad37d6738` |

The first three are AtomicChat's, `AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF` at revision `c4b679d3abdb77d18bfb3c8bab7cf8848471c458`, the last one is Kujirachan's,
`Kujirachan/Muse-Glimmer-1.5-30B-GSQ-RCO-CHiPS-Abliterated-GGUF` at `a4dbcaca03b023c94b4e592b4d0e68b7ae00da64`, for which 13 of the original file's 731 tensors were changed. AtomicChat's own tests give 0
refusals of 181 harmful questions where the original refuses 128, and 90.6% of 500 questions of MMLU for 89.8%. What was measured of all of these here is in
[results/glimmer.md](../results/glimmer.md#other-makers-files).

**Any other file of the model** runs too, a fine-tune among them, where its matrices are in packings that the engine computes: [custom-models.md](custom-models.md). The load holds the header to what the
kernels compute before it takes any memory, every setting and every tensor by its name, shape and type (`glimmer/shape.rs`), and refuses a file that says anything else in a sentence that names it.

## 3. A token from start to end

```
x = RMS(the token's row of the embedding, 1e-5)
for each of the 52 blocks:
    a = RMS(x, 1e-5) * w1                      x = x + RMS(attention(a), 1e-8) * w2
    f = RMS(x, 1e-5) * w3                      x = x + RMS(down(silu(gate(f)) * up(f)), 1e-8) * w4
logits = 20 tanh(0.196 * output(RMS(x, 1e-5) * w) / 20)

RMS(v, e) = v / sqrt(mean of v^2 + e)          silu(v) = v / (1 + e^-v)
```

Nothing waits for the processor inside a run: it hands over the embedding's rows, normed, and gets back a few logits a row, those that a pick can come to (`Logits::Likely` in `glimmer/plan.rs`). A run is a list of
kernels made once for its length and depth; the card gets its commands as one submission, and the next run's are recorded while it works (`glimmer/card.rs`).

## 4. The products

Nine tenths of a run is the product of a matrix with each position's numbers, and what one takes is what its bytes take from the card's memory, if the arithmetic beside it is cheap enough. The
card is at its power limit all the while, so an operation saved is time saved. That decided the form (`engine/src/slabs.rs`):

- **Whole numbers.** Of each 128 numbers that a product takes, the greatest sets a power of two, by which they are rounded to whole numbers of 16 bits. A weight, in every packing here but BF16, is a
  signed byte times a factor that a group of weights shares. So the products of a group are whole numbers and their sum is exact, in whatever order the card adds it up, and AMD's cards multiply four signed bytes at once and
  add them in one instruction (Vulkan's integer dot product): a 16-bit number goes in as two bytes, X = 256 H + L. A card that has no such instruction, as a Radeon RX Vega or RX 5000, multiplies one weight at a time in 32-bit floats, and adds up so few products at once
  that a float holds their sum without rounding (`engine/src/slabs/singles.rs`): the same sums, so the same bits ([what it costs](../results/glimmer.md#on-a-card-without-the-instruction-for-four-bytes)).
- **Slabs.** A slab is 64 rows with 64 threads along it, a thread a row, and what they load at a time lies side by side in memory. The bits of 128 weights are laid out anew at the load, so that four
  weights become four bytes in few steps, their scale beside them. Every weight comes back as the file has it: a test holds all 16 packings to ggml's decoders.
- **One order for the floats** that begin with a group's sum, whatever the number of positions: groups in turn, four quarters, four parts, each a chain of fused multiply-adds (order X, at the head of `slabs.rs`).

- **Threads that stay together.** The 256 threads of a group meet at the head of every 128 weights, so that they take the same inputs from the card's small scalar cache, and in longer runs four positions' sums are made side by side
  ([what it brings](../results/glimmer.md#a-product)).

A run of 8 positions takes 28.1 ms by the card's clock, where one alone takes some 22: seven tokens more cost a quarter more. That is what the draft model lives on.
(This section and the next are about exact numbers. How the same is done in 16 bits on AMD's matrix units, where fifteen tokens more cost a fourteenth, is in [section 9](#9-faster-reading-and-writing).)

## 5. The attention

(`glimmer_kernels/attention.rs`)

```
q, k, v, g = four products of a                                  32 queries, 2 keys and 2 values of 128 numbers, a gate of 4,096
q = RMS(q) * wq,  k = RMS(k) * wk                                by heads; in the 39 blocks with a window turned by their position, base 500,000
o = O(sigmoid(g) * sum over the positions seen of softmax(q k / sqrt(128)) v)
```

Queries 0 to 15 read the first key and value, 16 to 31 the second. **No greatest score is looked for**: queries and keys are normed, so a score lies within 43.8 either way, and its exponential stays far inside 32 bits even summed over a
million positions. So each block of 128 positions can be summed by itself, wherever it lies, and the blocks are added in their order. A piece of 8,192 positions takes 59 to 69 microseconds a block for a run of 8.
Keys and values are kept as 16-bit floats.

## 6. The draft model

The makers' draft model (`--head`; `glimmer/head.rs`) is five blocks of the main model's width that guess up to 15 tokens at once. It reads what five of the main model's blocks took in at each position. The main
model runs the guesses behind the last token in one run and keeps those that it would have written itself, so **a guess changes no text, only its speed**. That holds for a drawn reply as for the likeliest tokens.

**Guesses side by side.** Where the draft model is unsure of a place, a run takes its second and third choice too, each with what is likely to follow it: a tree of guesses in place of a line. Each row of the run sees the rows of its own line alone, by a mask of a bit for each. The attention's sums skip the others by adding +0, so a line's numbers are to the bit those that it has
alone. The rows that turn out to be the text are moved to their positions afterwards. In exact mode that holds while a run's positions lie in one tile of 64; elsewhere, one run in eight, the guesses are one line ([how it was found and what it brings](../results/glimmer.md#guesses-side-by-side)).

**How many guesses a run takes** (`glimmer/pace.rs`): none, 1, 3, 5, 7, 11 or 15, the likeliest ones, as many as bring the most tokens for their time. It goes by how sure the draft model was of each and by what runs of each length take on this card, which it learns on
the way. In 16 bits a run takes as long with one guess as with fifteen, so there it always has all of them. What it brings depends on the text:

| Text | Exact: tokens a run | tokens a second | In 16 bits: tokens a run | tokens a second |
|---|---:|---:|---:|---:|
| 3,000 tokens of code, drawn (the Benchmark tab's test) | 5.0 | 134 | 6.2 | 190 |
| a short program, the likeliest token each time | 6.9 | 178 | 8.5 | 263 |
| thinking, then a function, the same | 4.5 | 130 | 5.5 | 172 |
| an explanation in prose, the same | 3.1 | 91 | 3.7 | 114 |

Without it a run writes one token: 44 a second on a short reply that came at 106 with it, exactly.

**Its own products take inputs of one byte** where the main model's are exact, as Faster reading's do on a card without matrix units ([section 9](#9-faster-reading-and-writing)), which the main model's never do in exact mode. It may, because it only guesses: another guess costs time or saves some, and what is written is still what the main model picks. As many guesses were right as with 16 bits, 945 for 945 on a
program and 764 for 762 on the prose, and a guess took 6.36 ms for 7.08, which makes code come 2% faster.
Its ten matrices of 16 bits are rounded to 8 at the load, for 0.13 GB less in VRAM.

## 7. What exact means here

This is what the engine does by itself, and the app with its switch **Faster reading** off. Every weight enters as the number that its bytes stand for. **For one file, one prompt and one seed there is one text, to the last bit of its logits**, whatever the length of the runs it was cut into, however much of the model and its context lies in RAM,
and with the draft model as without. Each kernel has a twin in Rust that gives the card's bits on the processor (`--twin` runs the model by them, slowly). It holds because each sum has one order and each function is a fixed list of
operations that the driver may neither merge nor regroup, as for NemoChonk-Nano ([nemochonk.md](nemochonk.md#8-what-exact-means-here)).

**Two things are rounded on the way, and exact mode has them.** The numbers that go into a product are rounded to 16-bit whole numbers (section 4), and keys and values to 16-bit floats. The engine's other models multiply in 32-bit floats. Those round too, at each sum, and this is how far the two are
from a reference that computes the whole model in 32-bit floats, over the 320 tokens of a prompt and its reply:

| The products' inputs | KL from the reference, on average | At most | The same likeliest token |
|---|---:|---:|---:|
| 32-bit floats, as the engine first had them | 9.60e-7 | 1.43e-4 | 320 of 320 |
| 16-bit whole numbers, as it has them | 6.75e-7 | 3.89e-5 | 320 of 320 |
| 16-bit floats, which is not exact mode ([section 9](#9-faster-reading-and-writing)) | 1.43e-6 | 1.51e-5 | 320 of 320 |

So whole numbers are no further from the reference than floats, and a little nearer here. KL is how far the whole prediction of the next token is from the reference's; 0 is equal. For scale, a program that rounds the inputs to 8 bits
is 4e-4 to 3e-2 from its model ([modes.md](modes.md#what-further-from-exact-means)).

## 8. Where everything lies

**In VRAM, all that a token needs**, if the card has the room. With the draft model at a context of 32,768 IQ3_XXS takes 13.27 GB by Windows' count and IQ2_XS 11.69. The draft model is 1.80 GB of it. A position of the context takes 13,312 bytes, so 131,072 of them 1.74 GB, whose room the load
makes at once; the 39 blocks with a window hold the last 8,192 positions whatever the context. The first picture takes 0.22 GB more ([muse-glimmer-vision.md](muse-glimmer-vision.md#what-a-picture-costs)). The embedding stays on the drive, and its rows are read as
tokens need them; where 8.7 GB of RAM are free at the load, a thread brings all of its 2.7 GB there meanwhile, so that no run waits for a drive that dozes off between two rows. A load takes 6.7 to 8 s, or 5.5 without the draft model. While it reads the files the driver makes the kernels that runs will want. It keeps them, so only the first start after an update of the driver has that work, and there the first prompt was read in 0.50 s, where it took 3.72 as long as
each kernel was made when a run asked for it.

**What the card has no room for lies in RAM, where the card reads it**, with the same bits. The load decides by itself, by what other programs leave free (`glimmer/open.rs`), and says so in its line:

- *First the older part of a long context.* The card then holds the keys and values of the last positions, 32,768 at the least, and RAM those of all, in the 13 blocks that see them. At a context of 262,144 it held between 130,000 and 170,000 here, by what other programs left of the card. A chat slows down faster once it is longer than
  what the card holds but for 8,192: each 8,192 positions read in RAM cost a run 3.7 ms.
- *Then the matrices of the model's last blocks*, as few as make the room. Every run reads them over the card's link, some 31 ms for each GB by PCIe 4.0 x16. IQ3_XXS wrote the first 400 tokens of a short program at 129 tokens a second with all of it in VRAM, at 69.5 with 5 blocks in RAM and at 36.1 with 15.

The load leaves other programs 0.6 GB of the card where it holds all of the model and more than 32,768 positions, and 0.3 GB elsewhere, or what `KEYHOLE_SPARE_GB` says.

The first 500 tokens of that program by IQ2_XS on the same card, told to take no more VRAM than said (`--room`), at a context of 65,536:

| VRAM for all of it | Blocks in RAM | Reads a short prompt | Writes |
|---:|---:|---:|---:|
| as much as it wants | none | 374 tok/s | 130.3 tok/s |
| 11.2 GB | 5, 0.78 GB | 243 tok/s | 74.2 tok/s |
| 7.1 GB | 29, 4.83 GB | 83.5 tok/s | 24.3 tok/s |

A card that has only so much is a slower one as well, and none was tried. Windows lets a card read at most half of the PC's RAM.

**On a GPU that shares the PC's RAM** both parts come out of what is free of it. The load leaves 2 GB of that to the system, and a start that finds too little ends with a sentence that says how much the model takes and how much there is. No such PC has run it.

**Another conversation.** A text is its keys and values and nothing else. The server parks it in RAM while another is served (`KEYHOLE_PARK`, two of them as the app and `chat.sh` start it) and takes it back to the same places: 14,578 positions are 689 MB, away in 0.32 s and back in 0.12, where reading them again takes 40. It also
keeps long chats on the drive (`KEYHOLE_SAVED`, the app's **Keep long chats ready**; `glimmer/saved.rs`), from whose end a chat goes on after a new start. Both leave the bits that the text had.

**Going back.** Keys and values lie by position, so a text goes back to any place that its windows still hold, some 6,000 positions, and is read again from the start beyond that.

## 9. Faster reading and writing

`KEYHOLE_READ16=1`, the app's switch **Faster reading**, which is on unless it is switched off. Long prompts are rounded on their way through the model, and on some cards replies too. Elsewhere a reply is computed as ever, from keys and values that are a little off.

**Long prompts:**

- **On AMD's RX 7000 and RX 9000 cards and the Radeon 780M, 880M and 890M** weights and inputs become 16-bit floats, which the cards' matrix units multiply (`slabs/units.rs`), and the attention goes over the units too (`glimmer_kernels/attention/units.rs`). A prompt goes in runs of 320 positions on an RX 7900 GRE, where they have 32 without it,
  so that a weight is made ready once for many of them. 16,384 tokens were read at 1,088 tokens a second for 379.
- **On every other card** the products' inputs are rounded to one byte in place of two (`slabs/coarse.rs`): half the arithmetic, and half the memory for them. That needs no matrix units. The RX 7900 GRE read the same tokens at 548 so (`KEYHOLE_READ16_UNITS=0`), in runs of 32. Runs of 128 came later, which leave the same bits and use the weights that one group of threads asked for in the others too: an RX 6800 XT held at about 1,190 MHz went from 297 to 364 tokens a second by them and a smaller change of the kernel under Linux ([the measurements](../results/glimmer.md#in-one-byte)).
  They take 300 MiB more of the card's memory, and a load that has no room for them but by a block of the model in RAM keeps to runs of 32.

**Replies**, and prompts of up to 32 tokens at a time, go over the matrix units as well, where there is a draft model. `KEYHOLE_WRITE16=0` leaves them exact, and `KEYHOLE_WRITE16=1` alone has them so without the prompts.

- **The products** (`slabs/own.rs`). The units multiply 16 rows by 16 numbers of 16 columns in a step. For a long prompt each weight is made ready once, in memory, for hundreds of tokens; a run of 16 is too short for that to pay. Here a thread keeps a row of the matrix for itself and makes 16 of its weights at a time in its registers. They are a column of the units' factor as they stand there, and the
  numbers of the run's 16 tokens are the other factor: no weight is made twice, and none passes through memory. A subgroup of 32 threads holds both factors twice, and each half makes half of the sums. So each half gets rows of its own, 32 in all, and a second step with neighbouring tokens changed for each other makes the other half. No specification says that the halves keep to themselves. The load asks the
  card, by a product of whole numbers whose answer it knows, and leaves replies exact where it does not (`halves_apart` in `mma/lay.rs`).
- **On the RX 9000 cards** (`slabs/own/split.rs`) nothing is held twice: each of 64 threads has four of a factor's 16 numbers. So four threads share a row of the matrix, and each makes a quarter of its weights, 32 of every 128 that lie one behind another, and reads the inputs that go with them. Which of the 16 numbers they are called does not matter, for both factors call them the same.
- **A weight is a whole number times a half float** that 128 of them share. The whole number has 11 bits at most in nearly every packing and is a 16-bit float without rounding; the half float is multiplied with the sum of 128 products, in 32 bits. What is rounded are the inputs, and the weights of a few packings.
- **The attention** (`glimmer_kernels/attention/tree.rs`). Groups of threads each go over a stretch of the positions, 256 to 8,192 of them, and the stretches' sums are added up one after another. The units add 16 products at a time, and one of them that is nothing can still move the sum's last bit. So they get whole tiles of 16 positions that a row sees all of, and both ends of what it sees, 47 positions at
  the most, are added in 32 bits: a row has the bits that it has alone, whatever stands beside it.

So a run of 16 takes 25.2 ms by the card's clock for 41.8 in exact mode, and one of 1 23.5 for 21.9. The weights' 9.9 GB alone take 18 ms of that to be read, at the 540 GB a second that the card's memory gives.

**What it means for the output.** None of section 7 is about what is rounded so, but one promise of it holds: on one card one file, one prompt and one seed give one text, with any number of guesses and with a part of the model in RAM. It is another text than exact mode's as soon as a last bit decides a word. How far it is from the model, by three tests:

- Against the reference in 32-bit floats, over the 320 tokens of section 7, the KL is 1.43e-6, where exact mode has 6.75e-7 and 32-bit floats have 9.60e-7, and the likeliest token is the same at all of them.
- 2,048 tokens of documentation and code behind 14,336 others, read and computed in 16 bits: the same likeliest token as in exact mode at 2,044, with a KL of 1.1e-5, and the text's own tokens as likely as there, 1.7789 nats each and 0.0002 +- 0.0001 more.
- 24 made-up facts hidden in a text of 132,103 tokens, and each asked for twice: 48 of 48 answers were right, as with prompts alone in 16 bits or in one byte in a text of 175,989.

So we found no loss of quality in our tests. In one byte it is farther off: behind 14,579 tokens the likeliest token was the same at 197 of 200 places, with a KL of 1.8e-3. No tasks were scored ([the measurements](../results/glimmer.md#replies-in-16-bits)).

## 10. The chat format and the tokenizer

(`engine/src/muse.rs`) The model's turn is as many messages as it takes, each behind a header that says whom it is for: its thinking is a message to itself, a call one to the tool, its answer the one to the user. The engine renders a conversation as the file's own template does; the header of
`muse.rs` lists where it differs on purpose, above all that a conversation goes on with the day it began on for as long as the server holds it, in the context, in RAM or on the drive: the day stands in front of all that is said, and with another one all of it would be read again. A conversation that the server does not hold names today. A mark spelled out in a message is text and not a mark.

The template has four efforts, low, medium, high and xhigh, and names each to the model as a number (8, 32, 256, 512). A request that says nothing gets high. `none` gives low, and where there are no tools the prompt then opens the answer itself, so that nothing is thought. The file asks for temperature 1, top_p 0.95 and top_k 64.

The pre-tokenizer is `llama4` (`engine/src/tokenizer/tekken.rs`).

## 11. How it is checked

**The reference.** `lab/glimmer.py` computes the model straight from the file in 32-bit floats, in Python and numpy alone. It was held against llama.cpp's own program (b13708, on the processor) on a small made-up model in F32, which has nothing that llama.cpp rounds: a KL of 1.4e-10 on average and 1.1e-9 at most over 69 tokens, the same
likeliest token at each.

**The engine against the reference.** With a text of your own as `TOKENS.bin` (u32 numbers; `$E tokens $MODEL @TEXT.txt TOKENS.bin` makes one):

```
python -I lab/glimmer.py selfcheck                                                      # the reference, without a model
python -I lab/glimmer.py run $MODEL TOKENS.bin STATE SECONDS --logits all --tensors all # again until it says done
python -I lab/glimmer.py check STATE CHECK.bin
$E verify $MODEL CHECK.bin --ways 16,7,1                                                # the distances, and one hash for each length of run
$E run $MODEL TOKENS.bin --head $DRAFT --tokens 200 --hash --aside 5                    # the hash of a reply, here with 5 blocks in RAM
$E park $MODEL TOKENS.bin OTHER.bin [--drive]                                           # a text parked, or kept as on the drive, and taken back: the same bits
$E close $MODEL TOKENS.bin --own 2048 --writes --head $DRAFT                            # a text's last tokens, exact against read and computed in 16 bits
```

The 320 tokens of section 7 printed one hash in runs of 16 and of 7. A prompt of 14,579 left the same bits in runs of 16 and of 7 and with only 16,384 positions held by the card, and a reply was the same with 0, 5 and 15 blocks in RAM.

**Two gates** ([CONTRIBUTING.md](../CONTRIBUTING.md#the-gates)) hold a change of the engine to this: the hash of 200 tokens written behind a prompt of 1,354 (`$E run $MODEL engine/fixtures/glimmer-code-prompt.bin --tokens 200 --head $DRAFT --hash`), `cc5280acedfc20c4`, and that of a picture's rows.

**The draft model's guesses** are those of a second writing of it in the lab (`python -I lab/glimmer.py guess`), and the replies the same with and without it.

**Every kernel against its twin.** The unit tests give both the same numbers and ask for the same bits, and need no model file:

```
cargo test --release --offline --manifest-path engine/Cargo.toml --lib -- glimmer slabs muse
```

**The text side.** 471 of 471 texts are cut as llama.cpp's own program cuts them, 40 of 40 requests rendered as the file's template renders them (`lab/glimmerfixture.py`), and replies read right however their tokens come.

**Pictures**: [muse-glimmer-vision.md](muse-glimmer-vision.md#how-it-is-checked).

## 12. What it does not do

- **Films and sound**: not taken.
- **Never waiting**, **LoRA adapters** (`KEYHOLE_LORA`), **stale steps left out** (`--shed`): none of them, and a start that asks for one is refused by the flag's name. So are the flags for experts, `--ram-gb` and `--vram-gb`, which would have nothing to set.
- **A tune** (`engine tune`): its kernels have one form, the same for every card, so there is nothing to choose.
- **Other files**: the two of section 2 were run. Another of the same architecture loads if each matrix is in Q8_0, BF16, a K-quant, Q2_0 or an IQ packing from IQ1_S to IQ4_XS, and nobody has tried one.

## 13. Not checked

- An NVIDIA card, and most others than the RX 7900 GRE. In an emulator of an RX 9070 its kernels gave this card's bits, those for matrix units numbers as near as the tests ask for, and by AMD's compiler none runs out of registers on chips from the RX 6600 to the RX 9070 XT ([results/glimmer.md](../results/glimmer.md#on-radeon-cards-that-are-not-here)). An RX 9070 XT under Linux has run it since, with the same hashes in exact mode ([results/cards.md](../results/cards.md#muse-glimmer-and-the-newer-16-bit-reads-on-an-rx-9070-xt-under-linux-2027-01-01)).
- Other programs than Keyhole's app and Claude Code, which was given one small task ([there](../results/glimmer.md#claude-code)).
- More than 320 tokens against the reference, and languages other than English.
- The bits of a text longer than what the card would hold by itself. They were compared behind 14,579 tokens, with the card told to hold fewer; the text of 175,989 was judged by its answers.
- Answers to tasks: only the numbers were compared, not how good the model is, in either file.
