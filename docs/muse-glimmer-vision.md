# Muse Glimmer's pictures

[Muse Glimmer 1.5](muse-glimmer.md) sees pictures through a file of its own beside the model's, `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` (2.06 GB, in ISTA-DASLab's
repository of the model). This page says what a picture costs, how it becomes numbers in the model's context, and how that was checked. Every
number is of the reference PC with its RX 7900 GRE of 16 GB, on 30 December 2026.

`serve` takes the file after `--vision`, and the app gives it to the engine where it is on the PC. Without it a picture in a request is a line of
text, which tells the model that there was one. The terminal's `chat` takes no pictures, for this model as for the others.

- [What a picture costs](#what-a-picture-costs)
- [In the prompt and in the model](#in-the-prompt-and-in-the-model)
- [The encoder](#the-encoder)
- [Why at most 1,024 tokens](#why-at-most-1024-tokens)
- [How it is checked](#how-it-is-checked)
- [Where it differs from llama.cpp, and what it does not do](#where-it-differs-from-llamacpp-and-what-it-does-not-do)

## What a picture costs

| A picture of | Its size for the model | Tokens | Seconds to encode it |
|---|---|---:|---:|
| 640 x 488, a photo | 616 x 476 | 374 | 0.46 |
| 900 x 600 | 924 x 616 | 726 | 0.83 |
| 1200 x 800, a chart | 1092 x 728 | 1,014 | 1.18 |
| 1920 x 1080, a screenshot | 1176 x 672 | 1,008 | 1.15 |

The smallest take 0.4 s, in which the drive gives the file. Then the model reads the picture's tokens as it reads any others, 320 to 360 a second:
3 s for 1,000. A picture is encoded once for as long as the conversation has it, and the next question about it reads that question alone.

**VRAM**: 0.22 GB, from the first picture on. The model, its draft model and a context of 131,072 tokens held 14.62 GB by Windows' count, and 14.84
after the first picture and at the end of seven requests. With `--picture-tokens 1536` it is 0.27 GB, and with 2048 it is 0.34. A load that does not
find room on the card for the whole model and its context puts a part into RAM and takes all the VRAM it can use: with `--vision` it leaves
that much, which is what the matrices of one of the model's blocks take.

## In the prompt and in the model

A token is 28 x 28 pixels. A picture gets the grid of nx by ny tokens that keeps its shape best, at most 1,024 of them or `--picture-tokens N` (up to
4,096), and is resized to exactly that size by Pillow's Lanczos filter. What is transparent in it is laid on white. In the prompt it is

```
<|image_start|><|patch|><|patch|> ... <|patch|><|image_end|>
```

with nx times ny `<|patch|>`, where the message has it, in a user's turn or in a tool's result.

The encoder makes a row of 6,656 numbers for each token. In the model that row stands where the embedding of its `<|patch|>` would, and is normed as an
embedding is (`glimmer/picture.rs`). Nothing else of the model knows of pictures: each of those tokens has a position of its own and sees what is
before it. So runs may cut a picture anywhere with the same bits, a conversation with one is parked and taken back like any other, and the draft
model guesses behind one as it does behind text. A prompt that has a `<|patch|>` where no row stands is refused, since the model would then describe a
picture that it was never given.

## The encoder

It cuts the picture into patches of 14 x 14 pixels, adds a learned table's numbers for their places, and runs 50 blocks of width 1,536 with 16 heads
and 8,960 hidden numbers. In every fourth block and in the last a patch sees the whole picture; in the others it sees its window of 32 x 32 patches.
Behind them the four patches of a token are gathered and go through three matrices. Every matrix is in Q8_0, and the kernels compute in 32-bit
floats throughout: the last block's numbers reach 190,000, which 16-bit floats do not hold.

**The weights stay on the drive**, for the text model fills the card. For each new picture, or several at once, the file is read from end to end, a
block at a time, into one buffer of 39 MB of VRAM: while the card computes a block the next one comes. That is how NemoChonk-Nano's encoder runs
([nemochonk.md](nemochonk.md#13-pictures)), and the two share all of it (`engine/src/pixtral/`): each says as data what its passes compute, this one in
`engine/src/glimmer_vision.rs`. The patches lie in the memory window behind window, so that a window is a row of neighbours as a whole picture is,
and one kernel serves both. Every kernel is a fixed list of 32-bit operations with a twin on the CPU, so a picture has one set of rows on every card.

Where the time goes for 1920 x 1080 pixels, ms by the card's clock (`KEYHOLE_VISION_PROFILE=1`):

| | ms |
|---|---:|
| the feed-forward part | 589 |
| the attention's scores, softmax and sums | 243 |
| its four matrices, and the turning of queries and keys | 186 |
| between the kernels: the weights' way to the card | 107 |
| the norms, the two ends, the sums between | 28 |

## Why at most 1,024 tokens

Four pages of 48 random numbers each, as an app or a web page has them, were written down by the model at temperature 0 through the server. It got
none of the 192 numbers wrong at 1,024 tokens a picture, at 1,536 or at 2,048, the smallest letters 14 pixels high on a page of 1920 x 1080. More tokens cost
time (1.9 s to encode and 4.4 to read at 1,536, 2.8 and 6 at 2,048) and gave nothing here, so 1,024 stays, which is llama.cpp's limit too. A page with
smaller print may want more: `--picture-tokens 2048`.

## How it is checked

`MUSE` is the folder with the model's files, `F` is `engine/fixtures`, `E` the engine and `LL` the folder of a llama.cpp build:

```
MODEL=$MUSE/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf  SEES=$MUSE/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf
python -I lab/glimmer_vision.py selfcheck                                                 # the reference, without a model
python -I lab/glimmer_vision.py embed $SEES $F/nemo-strip-1700x200.png STRIP.npy          # its rows of a picture, 23 s
$E vision $SEES $F/nemo-strip-1700x200.png --against STRIP.npy                            # the engine's against them
$E vision $SEES $F/nemo-strip-1700x200.png --twin                                         # the same bits from the CPU, 43 s
python -I lab/glimmer_vision.py llama $LL $MODEL $SEES PICTURE.png THEIRS.npy --stages S.npz   # llama.cpp's rows, and each block's output
python -I lab/glimmer_vision.py blocks $SEES S.npz NX NY                                  # each block of the reference by itself against its
```

**The reference against llama.cpp.** `lab/glimmer_vision.py` was written from llama.cpp's graph, in 32-bit floats. llama.cpp (b13708, on the CPU) rounds the input
of every product to 8 bits, and this encoder spreads a rounding: on two whole pictures the rows lie 6.1e-2 and 1.4e-1 of their size apart. So each block was
held against llama.cpp's by itself, given llama.cpp's own input and its rounding: at the 50 blocks the median difference of a row is 1.1e-7 to
8e-7, and 1.9e-7 for the rows at the end. A block that sees windows where it should see the picture, or the other way round, is 1.5e-2 to 1.7e-1 off.
The resizing gives Pillow's pixels, every one.

**The engine against the reference**, by the size of the difference:

| Picture | over all tokens | over those with something on them | `rows hash to` |
|---|---:|---:|---|
| `nemo-words-448x112.png` | 2.4e-5 | 1.1e-5 | `eaa19f141c3a2a5f` |
| `nemo-strip-1700x200.png` | 3.3e-5 | 2.1e-5 | `ffb973fbaafbda69` |
| a screenshot of 1920 x 1080 | 5.4e-4 | 5.7e-5 | |

Four more, of 256 x 256, 300 x 200, 512 x 128 and 640 x 384 pixels, lie 2.0e-5 to 3.4e-5 off. The rows of blank paper hang on how the sums are rounded, as those of
NemoChonk-Nano's encoder do; in 64 bits the reference itself lies 4.3e-6 from its rows in 32. The card and the CPU's twins gave the same bits on the two
pictures of the table that the repository has, and on the one of 256 x 256.

**A picture in the text.** Sixteen tokens of a text were given as a picture whose rows are those tokens' own embeddings: the model's numbers were the same
bits, in runs of 16 and of 5. And `nemo-words-448x112.png`, the question what it says and the answer, "Seven red boxes ship on Tuesday at 4", 99 tokens in all,
went through `lab/glimmer.py` and the engine (`--rows` there, `--picture` here). Both see the words: each next one is all but certain, except behind "on", where the
line ends in the picture (a line break 0.53, "Tuesday" 0.47). The likeliest next token is the same at 99 of 99. The distributions lie 2.7e-6 apart on average (KL) at the text's 35 places, where a text alone has 1.6e-7, and 1.2e-3 at the picture's 64. The model itself
spreads roundings there: the reference with nothing changed but the engine's roundings, inputs of products in 16 bits and keys and values in 16-bit
floats, is 1.5e-4 off at the picture's places and 4.3e-7 at the text's.

With the draft model and without it the reply behind the picture was the same 63 tokens, 49 of 102 guesses right, at 106 tokens a second for 44. It was
the same 63 with 11.2 GB of VRAM for everything (`run ... --room 11.2`), where 11 of the 52 blocks lie in RAM. And a server that was started while
another program held 4 GB of the card put 12 blocks into RAM, found the room for its encoder (10.99 GB in use before the first picture, 11.19 with it, of a
budget of 11.65) and answered two questions about a chart right.

**Real pictures.** The model was asked through the server, by OpenAI's API and by Anthropic's, streamed and whole, at the settings of its makers: a bar chart
(the highest bar, the smallest difference of two, the sum of six, then the sum of the others and the title), a screenshot of 2480 x 1720 pixels (five
facts out of its tables and buttons), a photo of a newspaper as a JPEG (name, date, headline, price, an author), six shapes and their places, two pictures in one message,
and the screenshot again as a tool's result. Every answer was right. So were twelve in conversations with a picture each, two of them asked in turns: one of
1,024 tokens or more is parked while the other is served and goes on with its picture as it was, and a shorter one is read again and its picture
encoded again.

**Without the files**: the prompts, four requests with pictures among the 40 that are held against the file's own template; the encoder and the server on a
small made-up picture file (`glimmer_vision/tests.rs`, `server/tests/muse.rs`), whose rows agree with a second writing of the whole encoder in 64
bits.

## Where it differs from llama.cpp, and what it does not do

- llama.cpp drops a picture's transparency and shows whatever colour lies under it; here it is laid on white, as a person sees it on a page.
- llama.cpp goes past its limit for strips thinner than a token (20 x 3000 pixels under a limit of 16 tokens become 49); here the long side is cut
  to the limit.
- Films and sound are not taken, though the encoder's file has the weights for two frames at a time: a still picture fills both.
