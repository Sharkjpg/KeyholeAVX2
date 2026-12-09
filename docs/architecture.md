# How Keyhole computes a token

This is the path from a prompt to the next token on Qwen3.8-Flash-Next, one level deep: each part
says what it does, the sizes and times that explain it, and the file that does it. The numbers are
from the records in `results/`, named in brackets; [benchmarks.md](benchmarks.md) has the commands.

## The idea in one paragraph

The model file is 102 GB; the PC has 16 GB of VRAM and 32 GB of RAM. But a token does not read the
whole model. Each of the 48 layers has 512 experts and picks 10 of them, so a token reads 1.33 GB of
the experts' 68 GB, about 2%, beside 4.6 GB of fixed weights that every token reads
(`results/qwen.md`, "What a token of the big model reads"). So the fixed weights and the most used
experts live in VRAM, the next ones in RAM, and the rest stay on the SSD until a token picks them.

## The model, as far as the engine needs it

| Part | What it is | Where it runs |
|---|---|---|
| 36 linear-attention layers | Gated DeltaNet: a state of fixed size a layer (48 matrices of 128 x 128) instead of keys and values | GPU |
| 12 attention layers | ordinary attention; past 2,050 positions an indexer picks the best 512 blocks of four positions to attend to | GPU |
| a mixture of experts in every layer | a router scores 512 experts and picks 10; one shared expert always runs | GPU for experts in VRAM, CPU for experts in RAM |
| four residual streams | the model's "hyper-connections": the streams are mixed into each block's input and get its output back | GPU |
| an n-gram table | rows looked up by the last tokens, not multiplied | CPU reads 16 rows a token |
| the output matrix | 248,320 tokens by 2,560 | GPU |

An expert is three matrices of 921,600 bytes in IQ4_NL (32 weights in 18 bytes), 2,764,800 bytes in
all. The fixed weights are mostly Q8_0 (`results/models.md`; `engine/src/store.rs`). The model's
8-bit file has its experts in Q8_0 (32 weights in 34 bytes): 5,222,400 bytes an expert, so VRAM and
RAM hold about half as many (`results/qwen-q8.md`); the engine reads the packing from the file. The model is
written down section by section in `docs/qwen4exp.md`, and `engine/src/qwen4.rs` follows that
document's sections and names.

## The three tiers

```
                  VRAM (16 GB)                   RAM (32 GB)                SSD (the 102 GB file)
  holds           fixed weights 4.6 GB           24 GB locked:              every expert
                  about 3,500 experts            8,642 experts
                  keys and values, as needed     up to 8 checkpoints
  computed by     the GPU: 8 us an expert        the CPU: 45 us an expert   (read into RAM first)
  chosen by       the warm-up, then the          the warm-up, then          -
                  moves (below)                  "kept by worth"
  a miss costs    -                              -                          0.23 + 0.47 n ms a layer
                                                                            for n missing experts
```

**VRAM.** At load, a recorded warm-up decides which experts start in VRAM: the ones that 1,200
tokens of a Wikipedia article used most (`engine/fixtures/qwen-warm-wiki-1200.bin`, routing only, no
text). The hot set is as large as VRAM allows beside everything else, about 3,500 experts at load
(`results/qwen-check.md`: 3,570), with 500 MB kept free so that Windows does not move the engine's
memory into RAM (`results/qwen-kernels.md`, "What VRAM holds, by kind"). That is the engine's own
spare, which the gates use; the launch scripts and the app leave 0.6 GB for other programs
(`KEYHOLE_SPARE_GB`; `results/qwen-vram.md`, "The spare" and sections 6 and 7), which stays free while the engine
runs: the load makes the memory a session takes later. The engine gives buffers of
1 to 32 MiB memory of exactly their size, which wgpu would round up to a power of two: that is 122
more experts (`results/qwen-kernels.md`, "Exact-size memory"). A VRAM expert costs the GPU 8.0 us
(`results/qwen.md`, "A token outside the drive"). Files: `engine/src/tiers.rs` (where experts
start, which trade later), `engine/src/qwen4/open.rs` (`open_with`), `engine/src/gpu.rs`.

**RAM.** The launchers lock 24 GB for experts, 8,642 of them (`results/qwen.md`, "24 GB of RAM").
Locked means Windows cannot page them out; the engine asks for 25 GB of working set, retries for up
to 10 s, and takes less, a GB at a time down to 18 GB, if Windows refuses (`docs/setup.md`, "What can
go wrong"). Which expert leaves RAM is "kept by worth": every expert has a count of its uses, each
use fading to half in 400 tokens, and its worth is (1 + count)^2 / (1 + tokens since its last use).
On recorded routing that reads 14% fewer experts from the SSD than "the one unused the longest"
(`results/qwen-keep.md`); on two 250-token replies in the engine it was a few percent either way
(`results/qwen.md`, "A long prompt"). The CPU computes an expert in 44.6 to 45.0 us, where the floor
is 44.0 us: RAM gives the CPU about 62 GB/s, where its two channels carry 96, and why is not
known ([benchmarks.md](benchmarks.md), "The reference PC"). Files: `engine/src/store.rs`,
`engine/src/cpu.rs`, `engine/src/mxfp4.rs` (the 4-bit formats on the CPU).

**SSD.** An expert that neither holds is read straight from the model file, unbuffered, its three
matrices in parallel, by 8 reader threads. A layer that misses n experts waits 0.23 + 0.47 n ms: the
time is bytes over the drive's rate, however they are asked for (`results/qwen.md`, "Exact mode's
SSD part"). On Flash-Next's file as it lies on this drive, one matrix a read is the best size:
neighbours in the file read together (1.84 MB and more) give half the rate of single matrices at the
same depth. A fresh copy of 8 GB of the file gave single matrices 6.6 GB/s where the file gives 3.4 to
3.6, and pairs as much (`results/qwen-read.md`, "The drive by read size"). An expert counts as held from the moment its read starts, never from when it ends, so
what RAM holds after the same calls is the same on every run (`engine/src/store.rs`). That is what
lets two runs of the default mode write the same text.

## One layer of one token: the GPU and the CPU

```
  GPU   [ layer up to the picks ]--picks-->[ shared + VRAM experts ]-----wait-----[ next layer ...
  CPU                     (idle)          [ RAM experts ][ missing experts, when they arrive ]
                                                                          \
                                                         the CPU's sum ----> into the next layer's first kernel
```

- **The GPU** runs each layer up to the experts' input and the router's picks, then the shared
  expert and the picks VRAM holds. In a scripted session a token took, on the GPU's clock, 10.23 ms
  for the 48 layers up to their picks, 2.60 ms for the shared and VRAM experts, and 1.24 ms for the
  output matrix (`results/qwen-check.md`). The fixed weights are read at about 540 GB/s, near the
  card's measured 565 (`results/qwen-kernels.md`). Beside the kernels that wait more than they read, a small kernel
  reads the weights of five products a few kernels on into the card's 64 MB cache, so that they are not read cold
  (`results/qwen-kernels.md`, the twenty-first pass). Files: `engine/src/qwen4_kernels.rs` and `qwen4_kernels/` (the
  kernels, in WGSL), `engine/src/qwen4/step.rs` (`step_inner`: how a layer is dispatched).
- **The CPU** computes the picks RAM holds, and the ones missing from RAM once they arrive. A
  layer's missing experts are asked for the moment its picks are known and computed last. The CPU
  also reads each token's embedding row and its 16 n-gram rows. Files: `engine/src/cpu.rs`,
  `engine/src/store.rs`.
- **The hand-off.** A written token's GPU work is one submission, made during the token before. The
  two meet through memory that both keep mapped and two Vulkan events a layer: the GPU waits inside the
  submission for each layer's CPU sum, so nothing is read back and nothing submitted between layers
  (`engine/src/qwen4.rs` header and `engine/src/qwen4/step.rs`, `step_inner`). The picks' kernel
  writes the picks, and h′ where the CPU computes one of them, into RAM; the CPU writes its sum into
  VRAM where the card lets it (`engine/src/qwen4/encode.rs`, `encode_layer` and `encode_join`). Between two submissions this
  GPU spends some 49 µs whatever the CPU does (`kbench gaps`), so a token sent a layer at a time, as a
  run that was not made ahead still is (the first token after a prompt, a run of several positions),
  pays it at every layer (measured on a model the engine no longer runs: `results/archive/ornith.md`, "One
  submission a step").
- **Where a token's time goes in a real session**, by the engine's own lines over a session of 110
  requests (`results/client.md`): 29.42 ms a token, of which the layers 26.89 (encoding and
  submitting 4.42, idle until the picks 6.47, the CPU's experts that RAM holds 9.88, waiting for
  reads 4.93, the experts read and their sums 1.10), the moves 0.98, the token's rows 0.67, the
  logits 0.42, outside the engine 0.18.
- **The bits.** Every product's multiply-add in the kernels is written as one explicit `fma` in a
  fixed order, so a batch of positions gives each position the numbers a single step gives, to the
  bit, when every expert is where it was (`engine/src/qwen4.rs` header, "Traps"). The exception is a
  long piece's scratch (below), whose sums follow what RAM holds.

## A prompt: positions in pieces of 1,024

A prompt is read in pieces of up to 1,024 positions, layer by layer: the fixed weights are read
once for all positions of a piece, and each expert once for all positions that picked it. A piece of
512 positions or more computes the experts on the GPU by expert: VRAM's, and through a scratch
buffer those of RAM that 32 positions or more picked; the rest stay on the CPU. Where RAM holds most of
the experts (`KEYHOLE_SCRATCH_RAM=0` turns this off), the GPU takes the store's RAM as memory of its own
(VK_EXT_external_memory_host; IQ4_NL experts as the file has them), and while VRAM holds less than a
third of the experts the CPU packs none of the scratch's: the copy engine copies the most picked
from RAM into VRAM, a kernel lays them out as VRAM holds experts and the others from RAM itself,
among the indexer's scores, which a layer writes before it reads them; the same bytes as packed, so
the same sums. Nothing of it is taken at the load: the first piece of 512 positions or more that
meets VRAM holding less than a third of the experts starts a thread that has the driver take the
RAM, some 5 s, while the read packs the scratch as before (its pairs then 4 to 5% slower); the
pieces after the thread is done take the copy path, and a long read there is some 7% faster
(`engine/src/qwen4/direct.rs`, `results/qwen4-35b.md`, "The scratch's RAM taken when a read first
needs it"). A piece through the
scratch does not repeat to the bit, since its sums are added in an order that follows what RAM
holds; its picks do (`results/qwen.md`, "A long prompt" and "The context goes back"). A piece of 1,024 takes 111 to 165 ms a layer, 5.3 to 7.9 s,
and the drive is busy 73 to 97% of it: it reads 6,600 to 12,800 experts, because 1,024 positions
pick most of a layer's experts. So the drive is the floor of a prompt's speed, and it is nearly
reached (`results/qwen-read.md`). A prompt is always routed exactly, in every mode: it waits for the
SSD. During a piece, each layer's most picked experts trade places with VRAM's least used ones, so
the reply starts with the prompt's experts in VRAM. Files: `engine/src/qwen4/batch.rs` (`batch`, `piece`),
`engine/src/tiers.rs` (`bulk`). A switch, off by default: with `KEYHOLE_LEND=N` pieces are of up to N
positions, and the rows' part for positions past 1,024 holds experts while no longer piece runs; such a
piece empties it first, and the first token written after it fills it again from RAM (`Lend`;
`results/qwen-read.md`, "The batch's rows lent to experts"). And by default two long pieces go
through the layers together (`KEYHOLE_PAIRS=0` reads them one after the other), the GPU running one
piece's layer up to its picks while the CPU computes the other's experts, and RAM making room in a
layer once both are done with it; a 12,500-token prompt reads in a quarter less time
(`engine/src/qwen4/pairs.rs`; `results/qwen-read.md`, "Two pieces a layer at a time").

Since 2026-12-06, each keeping the sums and their order (`results/qwen4-35b.md`, "A second round on
reading and writing"): a piece of 32 positions or more that trades nothing and computes its VRAM
experts by position goes as a pair of its halves (`pairs.rs`, `halves`); a run of more than 8
positions takes its attention a workgroup a position and key head, each key and value read once for
the query heads that use it (`engine/src/qwen4_kernels/attention.rs`, `attend_group`), and its delta
rule's norms eight positions at a time; the CPU computes an IQ4_NL expert's gate and up for four
positions at a time over tiles of its columns that stay in a core's first-level cache
(`engine/src/mxfp4.rs`, `tiled_avx512`; a K-quant or IQ4_XS expert's for five or more, six at a time,
`engine/src/kquants.rs`, `tiled`); and where RAM holds every expert VRAM lacks, the moves a
piece makes once a layer is computed arrive late, packed by a thread of their own
(`engine/src/qwen4/moves.rs`, `move_up_late`). On Qwen4-35B-A3B's 4-bit-experts file a prompt of
100,000 tokens is read at 992 tok/s.

Since 2026-12-07 (`results/qwen4-35b.md`, "A lone piece of a prompt as its halves"): a piece that trades
goes as a pair of its halves too, both halves' picks in hand before the first half's experts, so that the
layer's choices (the moves, the scratch, the rounds of its experts by expert) are made once by the whole
piece's picks and every position keeps the bits it has in the piece alone (`batch.rs`, `Joint`); and while a
piece of 128 positions or more waits for its CPU experts, one workgroup keeps the card busy until the CPU
writes a word in RAM, where an idle card would slow its clock for the next layer (`busy.rs`).

Since 2026-12-08 (`results/qwen-read.md`, "A long read deep in a context"): the K-quant files' scratch is laid
out from RAM by the GPU too (`direct.rs`, `KSPLIT`: IQ4_XS split into codes and factors as `pack_expert` splits
it, Q4_K and Q5_K copied as stored; Q6_K packed as before), and the store's RAM goes to the scratch piece by
piece as the driver takes it. A long piece of a pair gives the scratch RAM's most picked experts while the CPU's
predicted time for the rest stays longer than what the GPU does meanwhile, and where it stays shorter even with
no scratch, the CPU takes VRAM's experts that RAM holds as well (`batch.rs`, `scratch_choice`, `Balance`: costs
measured on this PC, the choice by the counts alone, so the same calls choose the same; another split between
the CPU and the GPU, so a long piece's last bits are other ones). A run of more than 8 positions takes the
indexer's scores from a kernel of its own, a thread a block holding its key for 64 positions, IDX_SCORES's
words at a fifth to a seventeenth of its time (`engine/src/qwen4_kernels/long_scores.rs`); and where every gate
and up is IQ4_XS, a long piece's experts by expert take a thread a row for 16 pairs, each unit decoded once and
read a sum ahead, experts_many's sums in the same tree (`engine/src/kquant_rows.rs`).

Since 2026-12-09 (`results/qwen-read.md`, "A long piece's products on the card's matrix units"): a run of
512 positions or more computes its dense products (in Q8_0 and in the K-quants, but the output matrix)
and Qwen4-35B-A3B's experts by expert (but UD-IQ4_XS's, which keep the row kernel) on the card's matrix
units, in kernels the engine writes as SPIR-V (`engine/src/mma.rs`; wgpu's shader language has no
cooperative matrices). A position's 32 numbers of a block share a power of two and become int32s whose
four bytes are summed against the int8 weights exactly in int32; each output then adds its blocks in one
fixed order in f32, so a position's bits do not depend on the piece it is in. `KEYHOLE_MMA=0`: as
before. At a full context's load a read of 50,000 tokens is 18% faster on the 4-bit-experts file, 13% on
UD-IQ4_XS and 24% on UD-Q4_K_M (1,318, 1,233 and 1,134 tok/s).

## How VRAM's hot set changes while a session runs

What the model reads (a tool's result, a file) and what it writes (thinking, code, calls) use
different experts: in recorded sessions, the best hot set for the read tokens served 19.8% of the
written picks (`results/qwen-hot.md`, "What the kinds share"). So VRAM is changed in two ways:

1. **A prompt piece trades by its own counts**, but every expert that the model's own written
   tokens used ranks above every expert none used (`engine/src/qwen4/batch.rs` and `moves.rs`, the piece's trades;
   `results/qwen.md`, "Built: places in VRAM kept for what written tokens used").
2. **A written token moves up to 8 experts** (2 in exact mode): a pick that RAM holds, used most
   lately, takes the place of its layer's VRAM expert used least lately, and the one that leaves
   goes back into RAM behind the next token, not waited for (`engine/src/tiers.rs`, `trades`): the
   GPU copies it into mapped RAM before the newcomer takes its slot, and the CPU puts it into its
   place in RAM while it waits for the next token's picks, so the drive does not read it again
   (`engine/src/qwen4/moves.rs`, `trade`; `engine/src/store/slots.rs`, `prefetch_from`). In
   the scripted session, never waiting, 8 moves a token raised VRAM's share of the written picks
   from 40.1% to 49.7% and the speed from 25.7 to 27.3 tok/s (`results/qwen.md`, "Built: a step
   moves experts when never waiting too").

What it is worth: a reply's speed follows VRAM's share of its picks. In a session of 32 requests (S4
of `results/client.md`),
replies with under 50% of their picks in VRAM wrote 27.4 tok/s, those with 50 to 60% 31.9, and those
with 60% or more 35.2; a point of the share is about 0.5 ms a token (`results/qwen-kernels.md`, "A
session's speed against the short reply's 39 tok/s").

## The context: positions take VRAM only as it fills

Only the 12 attention layers keep keys and values: 52 KB a position, 49 KB of it keys and values
(`results/qwen-kernels.md`, the fourth pass). Taken at load for 131,072 positions, that room left
1,165 experts in VRAM where the load that shares the room holds 3,470 at the same context. So the room is shared: each of the 24 key and value buffers also holds the VRAM experts of two
expert layers, in the part the context has not reached. An expert is exactly 1,350 positions of one
buffer. Every 1,350 positions the keys reach one more slot: 24 experts leave VRAM and 24 move to
other slots, in about 1 ms, and nothing is allocated or freed after the load. Every run checks on
the CPU that its keys lie below the first expert, since the kernels check no index
(`engine/src/qwen4/room.rs`, `make_room` and `has_room`). Going back to a checkpoint keeps the room; a
context that starts again at position 0 (a prompt read from zero after a compaction) gets its
experts back (`come_back`).

| context | experts in VRAM at load | at a full context |
|---|---|---|
| 65,536 | 3,537 (before this design: 2,397) | 2,385 |
| 131,072 | 3,470 (before: 1,165) | 1,142 |

(`results/qwen-kernels.md`, the fourth pass, one run each, on a load where the driver's budget was
15.86 GB.) A full context still costs speed: [modes.md](modes.md) has the table. The attention
itself grows slowly with the context: the layers up to their picks take 0.015 ms more for every
1,000 positions held (`results/qwen-kernels.md`, "A context of up to 131,072 positions").

## Checkpoints: where a context goes back to

The linear-attention layers sum up every position before into their state, so a context cannot be
cut back by dropping positions. When a prompt differs from what the context holds (a reply sent
back changed, a retry, an interrupted turn), the engine goes back to a copy of the state.

- **A checkpoint** is 118 MB: the 36 layers' state (113 MB), their convolution windows (4.4 MB) and
  the n-gram layer's history. It lives in RAM, not in VRAM.
- **Up to eight** are kept (0.94 GB): one where every piece of a prompt ends (a reply starts there)
  and one every 1,024 written positions. When there are too many, the one leaves whose leaving opens
  the smallest gap for how far back it lies, so they stand close together near the end.
- **Cost:** 4.7 to 4.8 ms to keep one, 4.3 to 4.5 ms to go back.
- **Exact:** a reply after going back has the bits of the reply after reading from zero, wherever a
  read repeats to the bit.
- **What it saves:** a reply sent back with a word changed in it read 47 tokens in 0.97 s, where the
  engine before read all 3,409 again in 31.61 s.
- **Two are held in place.** One stays where the system text and the tools end, so a new
  conversation is read from there: its first request read 19 tokens in 0.81 s where it read 1,526
  from zero in 17.29 s (`results/client.md`, "The start of every conversation is read once"). With
  `--shed`, one stays at the edge of the history's short form, so the next shed is read again from
  there (`results/client.md`, "Stale parts of a history leave the prompt").

(`results/qwen.md`, "The context goes back".) Files: `engine/src/qwen4/keep.rs` (`keep`, `rewind`) and
`engine/src/qwen4/room.rs` (`leaves`), `engine/src/server.rs` (where a prompt differs).

## The modes, in the token's path

- **Exact** waits for every missing expert. Its gate is the lab's 32-bit reference
  (`lab/qwen4.py`).
- **Never waiting** (`--no-wait 0`, the default launcher mode, with the drafting head where its file is): while writing, the router picks
  only among experts VRAM and RAM hold, through a mask a layer that the CPU writes. A wanted expert
  that neither holds is stood in for by the best one held, with its own weight, and is read behind;
  only a layer's heaviest missing pick is waited for (`engine/src/qwen4.rs` header;
  `engine/src/qwen4_kernels/router.rs`, `PICK`).
- **Lighter weights** (`KEYHOLE_IQ4`, `KEYHOLE_KV16`): two projections read from 4-bit copies, and
  keys and values stored in 16 bits (the launcher `chat.sh` sets `KEYHOLE_KV16=1` for Qwen4-35B-A3B past a context of 131,072 positions, where 32-bit keys would take more VRAM than the weights leave).
- **The 8-bit file's always-used tensors** (`KEYHOLE_FIXED8=FILE`): 100 tensors every token uses,
  which the 4-bit file holds in IQ4_NL, are taken in Q8_0 from a file of their own, each by the
  product of its packing; the experts stay in 4 bits (`engine/src/qwen4.rs`; `results/qwen-mixed.md`).
- **A LoRA adapter** (`KEYHOLE_LORA=FILE`): as the loader reads a tensor the adapter names, W + (alpha /
  rank) · B·A is put back into the tensor's own packing, so that the kernels and VRAM's room are as
  without it (`engine/src/lora.rs`, called by `gguf.rs`; `results/qwen-lora.md`).
- **The model's 8-bit file** (`qwen-q8`, exact): its Q8_0 experts are computed on the GPU by kernels
  made from the IQ4_NL ones by their reads alone, and on the CPU by a product of their own in the
  4-bit kernel's order of operations; an expert's size is what changes what memory holds (above, "The model, as far as the engine needs it";
  `results/qwen-q8.md`).
- **The drafting head** (`--head FILE`; the launchers pass it wherever its file is, and
  `KEYHOLE_HEAD=0` leaves it out): a 49th layer, 2.2 GB on disk, drafts three tokens a pass
  (`--draft K`); the model checks them in one short run of positions, in two halves, the GPU on one
  while the CPU computes the other's experts. The head, its cache and copies of the recurrent state
  take the room of 847 experts in VRAM. The moves a pass makes are done while the head drafts:
  the card's copy engine (AMD's DMA engine, a queue beside wgpu's) copies the experts that leave
  VRAM, chunk by chunk, and the CPU packs the ones that come straight into their slots, a chunk
  once the copies out of its slots are done, through the window the card opens on its memory
  (Resizable BAR; the experts' buffers are made of memory the CPU maps). The checking run waits
  for both (`engine/src/qwen4/moves.rs`, `moves_dma`). `KEYHOLE_BAR=0` packs into RAM and copies
  into VRAM on the copy engine too; `KEYHOLE_DMA=0` puts all the copies on wgpu's queue. Code: `engine/src/qwen4/draft.rs`; the drafts' figures are
  in [results/now.md](../results/now.md), and the head's own page is [qwen4-mtp.md](qwen4-mtp.md).
- **Drafts copied from the context** (writing exactly with the head; `KEYHOLE_LOOKUP=0` turns them
  off): the engine holds the context's tokens and where each run of 2 to 32 of them last ended; a
  pass looks up the longest run its token ends, and the tokens that followed its latest earlier
  place are drafts too, up to 7 a pass, as far as a guard that counts how often such copies were
  kept, by the match's length, lets them go. Where the match is long the copy drafts alone and the
  head's steps are skipped; else the copy carries on where the head's drafts are its own. The model
  checks every draft. A file written again, an edit's old text: 7.4 tokens a pass for 2.6
  (`engine/src/qwen4/lookup.rs`; [results/qwen.md](../results/qwen.md), "Drafts copied from the
  context").

[modes.md](modes.md) has what each costs and gives.

## Pictures

With `--vision` the server reads the vision encoder's file (617 MB) when the first picture comes that
it has not seen, and keeps it from then on: 834 MB of RAM and some 95 MB of VRAM, 0.11 to 0.90 s to
encode a picture. A
picture is at most 1,024 tokens of the context, and its rows are kept by the hash of its bytes while
the conversation sends it again. The encoder works in the 0.5 GB of VRAM that the hot set leaves free
(`results/client.md`, "A picture reaches the model"). Files: `engine/src/qwen4_vision.rs`,
`docs/qwen4-vision.md`.

Qwen4-35B-A3B's vision part is the same encoder with F16 matrices and rows of 2,048, which the
encoder reads as stored; its text model takes the rows as Flash-Next's does, where `<|image_pad|>`
stands, turned by the same M-RoPE positions, and the server refuses at its start a vision part whose
rows are not the model's width (`docs/qwen4-35b.md`, "Pictures").

## The server and its two APIs

`engine serve` listens on 127.0.0.1 only, port 8080 unless told, and answers one request at a time
(`engine/src/server.rs`). It answers programs, not web pages: a request with an `Origin` header, or
under a `Host` that is not this PC's, gets 403 ([SECURITY.md](../SECURITY.md)).

- **OpenAI's chat completions** (`POST /v1/chat/completions`, `GET /v1/models`) in `server.rs`, and
  **Anthropic's Messages API** (`POST /v1/messages`, `/v1/messages/count_tokens`), which Claude Code
  speaks, in `engine/src/server/messages.rs`. Both stream and both carry tool calls.
- **Only what is new is read.** Each request is rendered whole in the model's chat format
  (`engine/src/qwen.rs`) and cut into tokens
  (`engine/src/tokenizer.rs`); only what follows the longest start it shares with the context is
  run, or what follows the latest checkpoint before a difference. The tokenizer keeps the texts of 256 bytes
  or more that the render before encoded, with their tokens, and a render takes them from there
  (`encode_text_kept`), so a long conversation is not encoded again with every request: 79 ms a
  request at 250,000 tokens became 5 (`results/qwen4-35b.md`, "What a served request costs before
  its read").
- **A client that goes ends the read.** Between the pieces of a prompt the server looks whether the client is
  still there (`engine/src/server/http.rs`, `gone`); where it has gone (a stop, a window closed), no further
  piece runs, the context keeps the tokens read so far, and the request's line of record says so. Before, the
  read ran to its end: a stopped conversation's 170,832 tokens, read from nothing after the engine's start, held
  the next conversation's first reply for 180 s. A later request of the same conversation goes on from what was
  kept.
- **The file's template picks the format.** A `qwen4exp` file is rendered with Qwen3.8-Flash-Next's
  template, or with Qwen4-35B-A3B's where the file's template is that text (`qwen::qwen4exp`,
  `engine/src/server/format.rs`): the same vocabulary, the same form of a call and the same reader.
- **The model's own turns are kept as written.** The server remembers the tokens of each reply, and
  a reply the client sends back unchanged in meaning is rendered as those tokens, so a `false` the
  client writes for the model's `False` does not send the whole prompt through again.
- **Thinking runs up to half of the reply's room**, whatever the effort (the effort is the template's
  instruction to the model; its makers set no cap), and thinking that only repeats itself is closed
  when it is seen to. At the cap the server writes the end of thinking as if the model had, and the
  model goes on to act.
- **A call the limit would cut** is ended by the server, for a tool that declares it takes such a
  call (`app/claude/tools-server.mjs`'s `write` does), so the client gets whole JSON.
- **A reply that only repeats itself is stopped.** The server counts, as each token is written, how
  many of the reply's last tokens in a row are each the token p before them, for every period p up
  to 400. 600 of them with a period of 200 or less close Qwen's thinking as the cap does, and the
  model goes on to answer; 2,000 with a period of 400 or less anywhere else (an answer or a call)
  end the reply as its limit does, with finish_reason `length` (the Messages
  API's `max_tokens`). That is four and six copies of a passage back to back at the least, so a
  passage written twice or three times never trips it. A token costs 400 comparisons, 0.24 us, and
  the log gives the period and the count. `KEYHOLE_LOOP_GUARD=0` turns it off.
- **Calls in other shapes are read.** Where the model drifts from its template's form (JSON in the
  wrapper, a parameter's tag as the opener, a call without its wrapper, and more), the reply's
  reader takes the call for a tool the request declares, and the log counts each
  shape; a call without its wrapper counts only where the turn ends after it, so an example quoted
  in an answer is not one. A call whose value quotes the template's own
  closer cannot be told from its end, and goes out with arguments that are not JSON, so that no
  client runs it (`engine/src/qwen.rs`; `results/client.md`, "Calls the model writes in other
  shapes").
- **Stale steps leave the prompt** with `--shed MARK` (off by default since 2026-12-05: `code.sh` gives it only where `KEYHOLE_SHED=N` names a mark, because a step held short is one the model no longer sees whole; [setup.md](setup.md) lists the variable):
  once a prompt would hold MARK tokens, all but the newest steps lose their reasoning, long
  arguments and long results (a long argument shows as `…`, with a note at the head of its result;
  a call the model writes with such a mark is never sent); the person's words and the model's
  answers stay whole. The newest
  steps stay whole, four at most and only as many as leave 4,096 tokens or fewer out of their short
  form (the newest one always), since a shed reads them all again (`results/client.md`, "Stale
  parts of a history leave the prompt" and "Nine sheds in one session").
- **Sampling** is the model file's own where a request names none: temperature 1, top-p 0.95,
  top-k 20 for Qwen3.8-Flash-Next, taken from the file by
  `engine/src/server.rs` and drawn by `engine/src/sampling.rs`. A draw takes 56 us
  (`results/qwen-served.md`).
- **The log** has one line of record a request, with counts and seconds only, never text; the
  app reads it (`app/host/status.mjs`). Words go into it only if `KEYHOLE_TEXT` is set, and a refused request's
  line is its kind and counts, never its message.

## The launchers and the tools

```
  Keyhole.exe (app/native) or Keyhole.cmd -> node app/main.mjs --app (the host) -> engine serve (app/engine)
                                                  |                                   ^
                                                  +-> "Open in Claude Code": a terminal: code.sh (KEYHOLE_SERVED=1)
                                                                                -> claude --bare  (ANTHROPIC_BASE_URL = the engine)

  From a terminal: code.sh -> chat.sh -> engine serve, then claude --bare on it
```

The scripts and the app leave 1.2 GB of VRAM to other programs, and end an engine by asking it first (the file `KEYHOLE_STOP`
names): it then ends between its GPU submissions, where ended in the middle of them it made Windows
reset the GPU's engine (`results/qwen-vram.md`).

- `chat.sh` holds the words for the modes (`bash chat.sh models`), takes the lock that keeps one
  engine running at a time (`.git/rig.lock`), and starts the engine with the mode's flags: a
  context of 32,768 unless `KEYHOLE_CTX` says more, 24 GB of RAM, and the vision file when serving.
- `code.sh` starts the server, then Claude Code with `--bare` (no plugins, hooks, memory or long
  system prompt: a session's first request is about 1,300 tokens), the tools Bash, Edit and Read,
  and the three tools of `app/claude/tools-server.mjs`: `mcp__files__write` (write or append a file inside the
  working folder), `mcp__web__search` and `mcp__web__fetch`. Claude Code runs every tool; the engine
  runs none (`results/client.md`).
- `serve.sh` serves the engine to other programs; `chat.sh` alone is a chat in the terminal.
- `app/host` is the host of Keyhole's own chat window, which talks to the engine's Messages API
  and runs the model's tool calls itself ([SECURITY.md](../SECURITY.md) says what it asks first); its
  page is `app/web`, and the app offers it beside Claude Code ([app.md](app.md)).
  Started by `Keyhole.cmd`, the same host is the app: it runs `code.sh` itself and starts, stops and
  restarts the engine from its window.

## The K-quants

The engine computes matrices and experts stored in ggml's K-quants Q4_K, Q5_K and Q6_K and in its
IQ4_XS, on the CPU (`engine/src/kquants.rs`) and on the GPU (`engine/src/kquant_kernels.rs`); the
store keeps each layer's packings and an expert's sizes by layer, a slot holding the largest, and the
CPU's experts and the moves take them as they take IQ4_NL's (`results/kernels-kq.md`). Q4_K and Q6_K
were built for a model the engine no longer runs (its records: `results/archive/ornith.md`); unsloth's files
of Qwen4-35B-A3B hold their experts and some of their fixed weights in all four, which the load
reads by layer and by tensor (`engine/src/qwen4/quants.rs`, [quants.md](quants.md)).

- **Exact in a stated order**: each weight is ggml's f32 value; the CPU's AVX-512 or AVX2 kernel gives its
  scalar reference's bits, a batch gives each position a step's bits on both processors, and the
  GPU's experts of a long batch computed by expert give those of a run of positions.
- **One skeleton, two decode steps**: the rows' loop, the batch, the threads and the reductions are
  written once (a Rust trait on the CPU, one WGSL text a kernel on the GPU), and only the step that
  turns a block's bytes into weights differs by format.
- **What memory holds**: a matrix takes the bytes it takes in the file, in RAM as stored and in VRAM
  as stored (Q4_K) or with each block's 2-byte scale moved to an array of its own (Q6_K).
- **The CPU at RAM's rate**: an expert takes what a plain read of its bytes takes, 86 µs for the
  removed model's experts of 5.3 MB and 29 µs for those of 1.8 MB.
- **The GPU**: a layer's 8 experts in VRAM for a step take 91 to 101 µs at 5.3 MB an expert (467 to 485
  GB/s, where the card gives a product 540) and, timed with the card warm, 33 to 38 µs at 1.8 MB,
  whose step's kernels run at their memory's rate plus some 2 µs a dispatch. A short run's products
  have shapes of their own for 2, 4 and 8 positions, and a batch's products and the experts by expert
  take their workgroups in blocks that the L2 holds (a piece's products 2.5 times as fast as in the
  grid's order).

## Where each thing is

The names say little by themselves: `qwen4` in a file's name means Qwen3.8-Flash-Next, whose
architecture the model file calls `qwen4exp`, and `qwen.rs` is that model's chat format. Nothing
is renamed. One line a source file of `engine/`:

| File | What it does |
|---|---|
| `engine/src/main.rs` | reads the command line and calls the commands in `engine/src/cli/`; a model's own commands (`back`, `against`, `mtp`, `vision`) are in its file |
| `engine/src/cli/` | the commands: `checks.rs` (`check`, `kernels`, `tokcheck`, `servecheck`), `tools.rs` (`keep`, `tokens`), `chat.rs` (`chat`), `serve.rs` (`serve`) |
| `engine/src/lib.rs` | the list of the engine's modules |
| `engine/src/qwen4.rs` | Qwen3.8-Flash-Next: the model's type and the header that explains the whole path (read it first) |
| `engine/src/qwen4/` | the parts of that model, a file each: `open.rs` (the load: fixed weights, buffers, kernels, the experts in their tiers, the head), `step.rs` (a token's step, never waiting), `encode.rs` (a run's GPU commands, made ahead), `batch.rs` (a prompt in pieces), `cpu_part.rs` (the CPU's experts, the checking run's halves, which experts never waiting reads), `draft.rs` (the drafting head and its checking run), `lookup.rs` (drafts copied from the context), `moves.rs` (experts trading places between RAM and VRAM), `room.rs` and `layout.rs` (VRAM's layout and the room a context takes), `keep.rs` (checkpoints, `rewind`), `kvram.rs` (with `KEYHOLE_KVRAM`, old positions' keys and values in RAM behind a cache of blocks in VRAM; its kernels in `qwen4_kernels/kvram.rs`), `rows.rs` (embeddings and n-gram rows from the file), `quants.rs` (the load of unsloth's files in K-quants and IQ4_XS), `picture.rs` (pictures in the context), `warm.rs` (the cache warm-up), `busy.rs` (the card kept busy while a piece waits for the CPU), `times.rs` (`KEYHOLE_TIMES`), `commands.rs` (`verify`, `mtp`, `against`, `back`, `run` and the rest); `tests.rs` |
| `engine/src/qwen4_kernels.rs` and `qwen4_kernels/` | Qwen3.8-Flash-Next's GPU kernels, in WGSL: `attention.rs`, `delta.rs` (the linear attention), `indexer.rs`, `experts.rs`, `router.rs` (the picks), `mixer.rs`, `ple.rs` (the n-gram update), `products.rs` (matrix products); `tests.rs` |
| `engine/src/qwen4_vision.rs` | Qwen3.8-Flash-Next's vision encoder: a picture to the rows the text model reads |
| `engine/src/qwen.rs` and `qwen/` | Qwen3.8-Flash-Next's chat format: `template.rs` renders a conversation (Qwen4-35B-A3B's template beside Flash-Next's), `reader.rs` reads a reply into thinking, text and calls, `markup.rs` holds the call shapes the model drifts into; the cap on thinking is in `qwen.rs` |
| `engine/src/scores.rs` | with `KEYHOLE_SCORES=FILE`, the router's best experts and their logits written for a study; nothing the model computes reads them |
| `engine/src/server/conversation.rs` | a conversation as the server reads it and the model's reply as it arrives, for both APIs and the chat format |
| `engine/src/store.rs` and `store/` | experts in locked RAM, reads from the SSD, kept by worth; the K-quants' packings and sizes by layer: `slots.rs` (what RAM's slots hold, reading ahead, keeping by worth), `readers.rs` (the reader threads), `copy.rs` (one read of a matrix) |
| `engine/src/tiers.rs` | which experts start where (from the warm-up's recorded routing), and which trade places later |
| `engine/src/cpu.rs` | the CPU's share of a layer: the experts RAM holds, on the CPU's threads |
| `engine/src/mxfp4.rs` | the experts' formats, IQ4_NL and Q8_0 (of the 8-bit files), and their products on the CPU (AVX-512, or AVX2 with the same bits); the small RAM's 3-bit form |
| `engine/src/simd.rs` | which vector instructions the CPU's kernels use: AVX-512, else AVX2, else plain code; `KEYHOLE_SIMD` lowers the choice |
| `engine/src/kquants.rs` | ggml's K-quants Q4_K, Q5_K and Q6_K and its IQ4_XS, and their products on the CPU (AVX-512, or AVX2 with the same bits): a dense matrix and an expert's three, for one position or a batch |
| `engine/src/kquant_kernels.rs` | the same products on the GPU, in WGSL, and how a K-quant matrix and an expert lie in VRAM |
| `engine/src/gpu.rs` | the Vulkan device through wgpu, and the few calls the engine makes on it; a stop asked by `KEYHOLE_STOP` |
| `engine/src/mma.rs` | a long piece's products on the card's matrix units: a small emitter of SPIR-V words, and the kernels written with it |
| `engine/src/kernels.rs` | GPU kernels of the experts in VRAM and a Q8_0 product, over packed weights, and their layout in VRAM |
| `engine/src/gguf.rs` | the model file's header: where each tensor is, the settings, the vocabulary; split files read as one |
| `engine/src/lora.rs` | with `KEYHOLE_LORA=FILE`, one LoRA adapter checked against the model and merged into the tensors it names as they load |
| `engine/src/tokenizer.rs` | text to tokens and back, written to give what llama.cpp gives |
| `engine/src/tokenizer/letters.rs` | the Unicode classes of characters the tokenizer needs, as tables |
| `engine/src/sampling.rs` | the next token from the logits: the most likely, or a draw with temperature, top-k and top-p |
| `engine/src/json.rs` | a JSON parser and writer of the engine's own |
| `engine/src/server.rs` and `server/` | `engine serve`: HTTP on 127.0.0.1, OpenAI's chat completions, the context kept between requests, the kept start, the shed, the log. By file: `http.rs`, `request.rs` (a request read and run), `generate.rs` (a reply written), `format.rs` (the chat format of the model a server runs), `pictures.rs`, `shed.rs` (stale history leaves), `repeats.rs`; `messages.rs` and `messages/convert.rs` are Anthropic's Messages API, for Claude Code |
| `engine/src/bin/kbench/` | the kernel benchmark: a token's GPU part without the model file, RAM's rate, and every kernel rewrite's bits against the kernel it replaced |
| `engine/src/bin/vramtake.rs` | takes the GPU's memory in steps beside an engine and prints Windows' counters each second (`results/qwen-vram.md`) |

Two files of the lab matter most to the engine: `lab/qwen4.py`, the 32-bit reference that exact
mode is checked against, and `lab/sim.py`, the tier rules and a clock to try a policy on a recorded
run without the model. `lab/README.md` lists every script of the lab.
