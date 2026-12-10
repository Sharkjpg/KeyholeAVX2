# Modes, effort and context

Three choices decide what a session costs and gives: the mode (how exactly the model is
computed), the effort (how long it may think) and the context (how much of the conversation it
holds). The app's Start page asks for the model's file, one of the modes that file has, and the effort and the
context; every pair of a file and a mode is one launcher word (`bash chat.sh models` lists them,
`app/models/catalog.mjs` pairs them with their files, and `node app/engine/modes.mjs WORD` prints the engine's
command for one). The speeds of the day,
for the default mode, are in [results/now.md](../results/now.md); every other number below is from a
record in `results/`, named in brackets, and most are one run.

## What "further from exact" means

A mode that changes the output is measured on the same tokens as exact: an exact run keeps 250
tokens it wrote and its predictions, and the mode then reads those tokens and predicts again. Two
numbers come out:

- **The same most likely token**: at how many of the 249 positions the mode's first choice is
  exact's.
- **KL**: how far the mode's whole prediction of the next token is from exact's, on average. 0 is
  equal.

For scale, on this model:

| | KL | the same most likely token |
|---|---|---|
| llama.cpp's CPU backend against its Vulkan backend, one short prompt | 5.42e-4 | |
| llama.cpp (its activations rounded to 8 bits) against the exact model, three short prompts | 4e-4 to 3e-2 | |
| the same rounding, on 400 tokens | 4.4e-2 to 4.9e-2 | another one at 6 to 8% of positions |
| one deliberate mistake in one layer | 5.7 | 10 of 46 |

(`results/qwen-lossy.md`, "How it was measured" and "What contradicts"; `results/qwen.md`, "Stage
1".) Short
prompts make every lossy variant look 40 to 140 times closer than it is, so every distance below is
on 250 tokens (`results/qwen-lossy.md`). Two kept replies are used: code after a 1,354-token code
prompt, and prose after a 46-token one.

## The modes

| Launcher word | Written, a short code reply | In a session | The same most likely token as exact, and KL: code reply; prose reply |
|---|---|---|---|
| `qwen-exact` | 22.8 to 23.5 tok/s without the head | 22.6 tok/s with the head, 18.6 without (a scripted session at temperature 0); drawn as the server draws, 18.1 and 17.0 | exact |
| `qwen` (the default) | 59.8 to 61.3 tok/s with the drafting head, 50.6 to 50.9 without (the 250-token reply; [results/now.md](../results/now.md)) | 46.3 to 46.9 tok/s with the head, 42.0 without (Claude Code sessions on this PC; the same page) | 240 to 244 of 249, 1.5e-2; 233 of 249, 2.7e-2 |
| `qwen-lean` | 46.8 and 47.3 tok/s | 35.5 tok/s where `qwen` wrote 30.9 (the same scripted session, one run each; see below) | its lighter weights alone, under exact routing: 241 of 249, 1.37e-2; 241 of 249, 7.48e-3 |
| `qwen-fixed8` (experimental: `qwen` with the 8-bit file's always-used tensors) | 39.0 tok/s where `qwen` wrote 39.9 in the same job (prose 36.2 for 36.8) | not measured | against the 8-bit file's exact output: 242 of 249, 3.50e-2; 233 of 249, 2.48e-2 (`qwen`: 234, 8.85e-2; 227, 4.66e-2) |
| `qwen-q8` (experimental: the model's 8-bit file) | 11.3 tok/s, the kept code reply (`qwen-exact`'s file without the head, the same hour: 21.6) | 7.5 to 8.6 tok/s, three replies in the chat window drawn as the server draws | exact on its own file; the 4-bit file's exact output against it: 234 of 249, 8.04e-2; 226 of 249, 3.74e-2 |
| `qwen4-35b` (another model: Qwen4-35B-A3B, never waiting, with its head) | 73.1 to 77.0 tok/s after the same prompt, 73.9 and 74.4 after the 46-token one | not measured | another reply than exact mode's; under one expert a token from the drive ([qwen4-35b.md](qwen4-35b.md)) |
| `qwen4-35b-exact` (the same, exact, with its head) | 77.8 to 80.3 tok/s, 70.3 and 72.5 | 67.4 and 75.5 tok/s, two sessions in the app, before its words set the cache warm-up and the head's list (77.3 tok/s for 66.5 on a 600-token reply with them) | exact on its own file ([results/qwen4-35b.md](../results/qwen4-35b.md)) |
| `qwen4-35b-q4` (the same model with its experts in 4 bits, exact, with its head) | 120.3 tok/s on 600 tokens after the code prompt, 101.6 after a session-like one | 115.8 tok/s, a session in the app (20 requests) | against the 8-bit file's exact output: 241 of 249, 1.68e-2; 243 of 249, 3.86e-2 ([qwen4-35b.md](qwen4-35b.md), section 9) |
| `qwen4-35b-unc` (OpenUncensored's copy of it, in the layout of `qwen4-35b-q4`) | 138.5 and 139.9 tok/s on 600 tokens after the code prompt, where `qwen4-35b-q4` wrote 129.4 in the same sitting (another reply) | not measured | exact on its own file; another model than the stock one ([qwen4-35b.md](qwen4-35b.md), section 10) |

(`results/qwen.md`, "A token outside the drive" and "The head in a session"; `results/qwen-lossy.md`,
"Closer to exact"; `results/qwen-kernels.md`, the third pass; `results/client.md`, the sessions;
`results/qwen-check.md`; `results/qwen-q8.md`; `results/qwen-mixed.md`.)

### Qwen4-35B-A3B's words, by file

Each file of Qwen4-35B-A3B has its own word, and each word is exact to its file with the model's own drafting head
where its file is, except `qwen4-35b`, which is never waiting. The 4-bit and 5-bit files run as `qwen4-35b-q4`
does: the head's 4-bit copy where it has been made, 16 GB of RAM (17 for UD-Q5_K_XL and UD-Q6_K_XL, whose experts
are larger), the experts' checking run in one piece (`chat.sh`, `app/engine/modes.mjs`). Where a reply's text is
drawn, the exact words keep the head's drafts by rejection sampling (`KEYHOLE_REJECT=1`, which `chat.sh` and the app
set; `0` turns it off): every token is still a draw from the file's own distribution, but a seed no longer gives
the text it gives without the head (`results/qwen4-35b.md`, "The head's drafts kept by rejection sampling, built").
The speed is the one
reply each file wrote after the IQ4_NL-experts file's kept code reply, with every token's logits kept (which costs
each some 10%), in one sitting; the distance is from the 8-bit file's own output on the code reply and on the
prose reply (`results/quants.md`, "The CPU's experts of several inputs, and an AVX2 path"; files in
[quants.md](quants.md)).

| Launcher word | The file | Written, tok/s | KL from the 8-bit file: code; prose |
|---|---|---|---|
| `qwen4-35b-exact` | the 8-bit file (`Qwen4-35B-A3B-Q8_0`), exact | 77.8 to 80.3 (above, another reply) | it is the reference |
| `qwen4-35b` | the same file, never waiting | 73.1 to 77.0 (above) | another reply than exact's |
| `qwen4-35b-q4` | the experts in IQ4_NL, made on this PC from the 8-bit file | 133.87 | 1.37e-2; 3.86e-2 |
| `qwen4-35b-iq4xs` | unsloth's UD-IQ4_XS | 134.91 | 1.77e-2; 3.64e-2 |
| `qwen4-35b-q4km` | UD-Q4_K_M | 118.21 | 1.20e-2; 3.41e-2 |
| `qwen4-35b-q4kxl` | UD-Q4_K_XL | 119.24 | 9.44e-3; 2.73e-2 |
| `qwen4-35b-q5km` | UD-Q5_K_M | 114.99 | 5.90e-3; 2.01e-2 |
| `qwen4-35b-q5kxl` | UD-Q5_K_XL | 106.47 | 4.70e-3; 1.16e-2 |
| `qwen4-35b-q6kxl` | UD-Q6_K_XL | 103.76 | 5.38e-3; 6.23e-3 |
| `qwen4-35b-unc` | the uncensored copy, experts in IQ4_NL, made on this PC | above | not measured |
| `qwen4-35b-unc-q8` | the uncensored copy's 8-bit file (OpenUncensored's), exact, with the stock model's head | not measured | exact on its own file |

With the 4-bit and 5-bit files every expert but some 180 of UD-Q5_K_XL's and UD-Q6_K_XL's is in VRAM or RAM (those
two read the drive for 0.2 to 0.3% of a reply's picks), so never waiting would stand in for almost none: those
files have an exact word only. The K-quant
files write 11 to 22% slower than the IQ4_NL-experts file (UD-IQ4_XS is within 1% of it) because VRAM holds fewer
and larger experts and more picks fall to the CPU. A CPU without AVX-512 computes the experts through AVX2, the same
bits, and 3 to 5% slower on the project's PC when forced ([results/avx2.md](../results/avx2.md); `KEYHOLE_SIMD`).

### Exact (`qwen-exact`)

**What it is.** The model as its file has it: every expert a token picks is computed, and a token
waits for the SSD when an expert is not in memory. Against the lab's 32-bit reference
(`lab/qwen4.py`), 46 tokens give all 2,208 expert picks the same and a KL of 1.3e-9 (`results/qwen.md`,
"Stages 2 and 3").

**On a long text**, exact means the reference's picks until the first near tie. On 2,150 tokens no
pick differed in the first 1,845; there a layer's tenth and eleventh experts were one part in a
million apart, the engine took the other one, and from there about 1% of picks differ. Two correct
32-bit implementations meet such a tie about once in 100,000 picks (`results/qwen.md`, "The
indexer").

**What you gain.** The model itself, and runs that can be compared token for token. The launcher
adds the model's own drafting head (2.3 GB of VRAM, 847 experts' room), which drafts up to three
tokens a pass for the model to check: the same text as without it (shown at temperature 0, and
drawn with the same seed), 22% faster in a scripted session at temperature 0 (18.6 to 22.6
tok/s). Drawn as the server draws, the same session's first five requests were 6% faster (17.0 to
18.1 tok/s, 95% of the drafts kept), a code reply 10% and a prose reply 3% (`results/qwen.md`, "The
head in a session"; [qwen4-mtp.md](qwen4-mtp.md), section 14).

**Long prompts in pieces of 2,048** (`KEYHOLE_LEND=2048`; no launcher word sets it). A prompt is read in
pieces of up to 2,048 positions, and the batch's rows' part past 1,024 holds experts while no longer
piece runs. A 1,354-token prompt read in 10.2 to 11.2 s where pieces of 1,024 took 14.2 to 15.9, and the
reply after it wrote the same text, the head keeping the same drafts; but it wrote 3.7 to 6.0% slower,
more than replies without the switch differ among themselves, and read more of its picks from the drive
(5.8% for 5.5), VRAM holding some 25 experts fewer. A session writes far more than it reads, so the
switch could cost it time. The load lends only where the budget VRAM will have keeps its 0.5 GB free
beside all it then holds, and its line says the budget it found: with the head, up to a context of about
117,000 positions (`results/qwen-read.md`, "The batch's rows lent to experts"). Never waiting, the reply
after a lent read was slower, or stood in for more of its picks, in four jobs of six.

**What you give up.** Speed: a token waits 12.4 to 15.7 ms for the SSD, because 23 to 25 of its
experts are not in VRAM or RAM (`results/qwen.md`, "24 GB of RAM" and "Exact mode's SSD part"). Its speeds predate the
last kernel work (`results/qwen-kernels.md`), so they may be a little low. Not run in the release
check (`results/qwen-check.md`).

**Drafts copied from the context**, beside the head's, wherever a pass writes exactly (`KEYHOLE_LOOKUP=0`
turns them off; never waiting they are off unless `KEYHOLE_LOOKUP` is set: there their room in VRAM
made more picks stood in for and the code reply further from exact, `results/qwen.md`, "Copied drafts
never waiting"). The model checks every draft, so the output is the
mode's own: with the hot set pinned, the logits of 150 tokens were the same bytes with and without
them. Their four further copies of the recurrent state take the room of 149 experts of
Qwen4-35B-A3B's 4-bit file (`results/qwen.md`, "Drafts copied from the context"); where a checking run goes in one
piece (`KEYHOLE_HALVES=0`, as Qwen4-35B-A3B's words start), the delta rule's state is held in two copies however
many positions a pass checks, a refused draft's kept positions walked again (`results/qwen-kernels.md`, "The
twenty-second pass").

### Never waiting (`qwen`, the default: what the scripts start with no word)

**What it is.** While the model writes, the router picks only among the experts VRAM and RAM hold.
A wanted expert that neither holds is stood in for by the best one that is held, with its own
weight, and it is read into RAM behind the token. A layer's heaviest missing pick is still waited
for. A prompt is routed exactly. Two runs with the same experts in memory write the same text
(`results/qwen.md`, "Never waiting for the SSD").

**What you gain.** Exact's 12.4 to 15.7 ms a token of waiting for the SSD fall to 1.6 to 2.1 ms on
the short code reply and to 4.9 to 7.1 ms in sessions, where more is stood in for and read behind
(`results/qwen.md`, "Exact mode's SSD part"; `results/qwen-served.md`, "What is kept, and its
checks"; `results/qwen-kernels.md`, "What a token that never waits still waits for";
`results/qwen-check.md`; `results/client.md`, "Real sessions of Claude Code on the engine", S8). Its speeds
are in [results/now.md](../results/now.md).

**What you give up.** In a session 6 to 10% of a reply's picks are stood in for (`results/qwen.md`,
"Real sessions"). The most likely token is exact's at 240 to 244 of 249 positions on the code reply,
233 on the prose one, with a KL of 1.5e-2 and 2.7e-2: within llama.cpp's own rounding on 400 tokens
(`results/qwen-kernels.md`, "Old positions for less VRAM"). On fifteen small tasks (five at each of
three efforts) it gave the final answer exact gave in all fifteen, in 25 to 29% less time: exact at
temperature 0, one run of each mode, never waiting's replies one sample each (`results/qwen.md`,
"Tasks answered by the big model"). The release check solved five developer
tasks of five (`results/qwen-check.md`).

**With the drafting head, where its file is** (since 2026-11-30; `KEYHOLE_HEAD=0` or the app's
switch turns it off). It is faster, in the code reply and in sessions (figures in
[results/now.md](../results/now.md); the sessions did different work, so that comparison is rough).
Its 2.2 GB of VRAM leave fewer experts there: 5.9 to 6.7% of a session's picks stood in for, 5.2%
without it. Before the checking run went in two halves (the GPU on one half while the CPU computes the
other's experts), a pass of four positions cost 3.7 steps here, and the head was slower
(`results/qwen.md`, "The head in a session").

### Lighter weights (`qwen-lean`, experimental)

**What it is.** `qwen` with two switches: the attention's query projection (`attn_q`, the 12
attention layers) and the linear attention's input projection from layer 20 on (`attn_qkv_gate`)
read from 4-bit IQ4_NL copies instead of the file's 8-bit ones, 33 of 48 layers in all; and the
attention's keys and values in 16-bit floats instead of 32. You make the copies once
([setup.md](setup.md), step 6: about 200 s, 2.9 GB on disk).

**What you gain.** 629 MB less to read a token and half the bytes a position: 3,800 experts in VRAM
for 3,570, and the layers up to their picks in 8.92 ms for 9.97. The short code reply at 46.8 and
47.3 tok/s. In the release check's scripted session it wrote 35.5 tok/s where `qwen` wrote 30.9, with
its calls and answers as good; but that `qwen` run had RAM not locked and its first two replies
slow (replies 3 to 8 alone: 31.5 tok/s), the two runs wrote other tokens, and each ran once
(`results/qwen-lossy.md`, "What the chosen set keeps"; `results/qwen-check.md`). In
a real session of 110 requests at a context of 131,072 it wrote 33.5 tok/s, and 1 of 110 tool calls
failed (`results/client.md`).

**What you give up.** Distance. Under exact routing the copies and the 16-bit keys together are as
far from exact on the code reply as never waiting alone is (KL 1.37e-2 for 1.5e-2), and nearer on
prose (7.48e-3 for 2.7e-2). The 16-bit keys and values alone cost 5.21e-3 and 3.70e-3. How far the
copies and never waiting are from exact together was not measured, nor on more than one code text
and one prose text; the set chosen sits on a plateau where its neighbours measured 1.8e-2
(`results/qwen-lossy.md`, "Closer to exact"). Without the copies on disk this mode does not start.

**On code**, one small comparison, twelve modules a mode written to a spec with thinking off: this
mode passed every check in 4 of 12 modules and 165 of 272 checks, the default in 3 and 193, exact in
3 and 168. Twelve modules do not tell two modes apart by less than a gap like 0 against 5, so this
shows no difference and proves none absent; a sign against this mode in the first six modules did
not come again in the next six (`results/qwen-code-by-mode.md`). In one real job in the app this
mode wrote 23,855 tokens in 13 minutes and was stopped unfinished, where the default finished the
same job in 7 minutes with 13,258 (`results/client.md`, "One job on every Qwen mode").

### The 8-bit file's always-used tensors (`qwen-fixed8`, experimental)

**What it is.** `qwen` (never waiting, the 4-bit file's experts) with the 100 tensors every token uses that the
4-bit file holds in 4 bits (the mixers' `hc_ffn_down_inject` and `hc_ffn_up`, the output mixer's two, the
n-gram layer's `ple_key` and `ple_value`) in 8 bits, as the model's 8-bit file has them. They come from a file of
0.38 GB taken once from the publisher's 8-bit file, by range requests or out of a copy on disk
([setup.md](setup.md), step 6), which the engine reads with `KEYHOLE_FIXED8`; it needs no 8-bit file
to run. 0.18 GB more of VRAM: 50 to 62 experts fewer there.

**Why.** Most of the 4-bit file's distance from the 8-bit file is in those tensors, not in the experts: on the
two kept replies, exact with them is 2.27e-2 and 1.73e-2 in KL from the 8-bit file's exact output, where the
4-bit file is 7.9e-2 and 3.8e-2 (`results/qwen-mixed.md`). Never waiting with them is 3.50e-2 and 2.48e-2 from
it: nearer than exact on the 4-bit file. So it is further from `qwen-exact`'s output than `qwen` is (4.48e-2 and
3.47e-2 for 1.56e-2 and 1.62e-2 in the same jobs): it moves towards the 8-bit file. A distance, not a quality:
no task was answered with it, nor with the 8-bit file.

**What it costs.** Nothing measurable in speed: one pair of runs each, never waiting 39.0 and 36.2 tok/s
written where `qwen` wrote 39.9 and 36.8, exact 22.7 and 18.8 for 21.2 and 19.8; the GPU's part grows by 0.2 ms
a token. Its gate: `KEYHOLE_FIXED8=... verify ... --vram-gb 9 --still` against the lab's reference with the
same tensors, all 2,208 picks, `ea412485abac5386` (`results/README.md`); written with `qwen-exact`'s drafting head it holds too, and the head keeps a little more of its drafts (143 of 149 for 137 of 144). At a context of 131,072 it holds 61 experts fewer in VRAM never waiting and 101 exact with the head (`results/qwen-mixed.md`). Not the same bits as `qwen`.

### The 8-bit file, exact (`qwen-q8`, experimental)

**What it is.** The same model from the same repository's 8-bit file. Its experts, and five small
tensors, are in Q8_0 (8 bits a weight) where the default file has IQ4_NL (4 bits); everything else
is the same. It is computed exactly, as `qwen-exact` computes the 4-bit file, without the drafting
head. Against the lab's 32-bit reference on this file, the gate's 46 tokens give all 2,208 picks
the same and a KL of 1.0e-9 (`results/qwen-q8.md`). It needs the 162.6 GB file
([setup.md](setup.md), step 4).

**What it shows: how far the 4 bits move the output.** On the two kept replies, against the
4-bit file's exact output, beside the other modes:

| | the same most likely token: code; prose | KL: code; prose |
|---|---|---|
| the 4-bit file against the 8-bit file, both exact | 234 of 249; 226 of 249 | 8.04e-2; 3.74e-2 |
| never waiting against exact, both on the 4-bit file | 240 to 244 of 249; 233 of 249 | 1.5e-2; 2.7e-2 |
| `qwen-lean`'s lighter weights under exact routing, on the 4-bit file | 241 of 249; 241 of 249 | 1.37e-2; 7.48e-3 |

So the 4-bit experts move the output further than any mode moves it from the 4-bit file's own
exact output: on code five times never waiting's KL, on prose 1.4 times. The 8-bit file's top
token differs at 6 to 9% of positions, and most of those are not near ties. That is a distance,
not a quality: no task was answered with the 8-bit file, and which file answers better is not
shown.

**What you give up.** Half the speed. An expert is 5.2 MB for 2.8, so VRAM holds about 1,750 of
them for 3,300 to 3,600, and RAM 4,584 for 8,642. A written token then reads 57 to 70 experts
from the SSD, where the 4-bit file reads 20 to 22. In the same hour, the kept code reply was
written at 11.3 tok/s (21.6 for the 4-bit file, exact, without the head) and the prose reply at
9.4 (19.0); the code prompt was read at 87 tok/s (132). In the chat window the replies came at
7.5 to 8.6 tok/s, after a load of about 20 s: 20,000 written tokens take about 40 minutes.

### A LoRA adapter (`KEYHOLE_LORA`, with a Qwen3.8-Flash-Next or a Qwen4-35B-A3B word)

**What it is.** One LoRA adapter in llama.cpp's GGUF format for adapters, named by `KEYHOLE_LORA=FILE` (in the app,
the setting "LoRA adapter"), merged into the tensors it names as the model loads: W + (alpha / rank) · B·A, put
back into each tensor's own packing, Q8_0 rounded as ggml rounds. The merged tensors keep their sizes and kernels,
so what follows the load is as without it. The engine's merge gives the bits of the lab's merge of the same adapter,
and the gate holds against the lab's 32-bit reference with it: all 2,208 picks, KL 3.7e-9 (`results/qwen-lora.md`).

**What it costs.** Nothing measurable but the merge's time at the load: with an adapter of rank 1 for 96 tensors,
2.1 s, and a short code reply written at 42.38 tok/s where the same run without it wrote 42.63, the GPU's part up
to the picks 10.01 and 10.00 ms a token (one pair of runs).

**What it changes.** The output, as the adapter means to: that adapter moved the two kept replies' most likely
token at 9 and 11 of 249 positions, KL 2.70e-2 and 1.09e-2 from the model without it, the size its card gives. One
adapter a start, merged into the tensors the GPU holds in Q8_0, F32, F16 or BF16; what it refuses is in
[limits.md](limits.md). An adapter it cannot merge stops the engine at the load, with one line that says why.
An adapter is made for one model's tensors (Qwen4-35B-A3B's are narrower than Flash-Next's), so the app has a
setting for each model and gives only that model's to a start; `chat.sh` leaves out an adapter whose file name says
Flash-Next on a Qwen4-35B-A3B word. On Qwen4-35B-A3B's 4-bit-experts file one adapter of rank 3 merged 80 tensors
in 0.2 s (`results/qwen4-35b.md`, "A LoRA adapter on the 4-bit-experts file"; [app.md](app.md), "Settings").

## Effort: how hard a reply thinks

The model thinks before it answers or calls a tool. The effort is what the model's template tells it:
Qwen4-35B-A3B's takes low ("keep your thinking brief"), high (its default) and xhigh ("think carefully
through the task, validate key assumptions"); medium is high there, max is xhigh. Flash-Next's takes low,
medium and xhigh, high and max being xhigh. None turns thinking off. The models' makers set no cap on
thinking: Qwen4-35B-A3B's card recommends thinking for coding and agentic work and allows up to 262,144
tokens of reasoning. So the server closes the thinking only where it reaches half of the reply's room
(its `max_tokens`, or the context left), leaving the other half to act, or where it only repeats itself.
At that point the server writes the end of thinking as if the model had, and the model goes on to its
answer or its call (`engine/src/server.rs`; `results/client.md`, "A cap on how long a reply thinks").
Claude Code's room is a quarter of the context (`code.sh`), so its replies think up to an eighth of it:
4,096 tokens at 32,768, 32,768 at 262,144. The app gives a reply a quarter of the context, at xhigh and
max at least 16,384 and 32,768 tokens, up to half of the context ([app.md](app.md)).

Until 0.1.2 each effort also had a cap of its own, below:

| Effort | Thinking capped at | What was seen |
|---|---|---|
| low | 1,024 tokens | S7, a session of 57 requests (`qwen-lean`, context 65,536): the cap closed 16 replies' thinking; of those replies' calls 5 of 14 failed, of the others' 6 of 41 (the capped replies were also the long ones, so the two causes are not apart); thinking was 27% of the tokens written |
| medium (the launchers' default) | 2,048 tokens | S8, a session of 110 requests (`qwen-lean`, context 131,072): the cap closed 3 replies' thinking; thinking was 51% of the tokens written; 1 of 110 tool calls failed. A session of 262 requests on Qwen4-35B-A3B at 262,144: 26 replies closed |
| high | 4,096 tokens | S5, a session of 36 requests (`qwen`, context 65,536): 4 of 34 replies thought past 1,024 tokens and 2 reached the cap |
| xhigh | 8,192 tokens | not measured: no session or task has run at it |
| max | 16,384 tokens | not measured: no session or task has run at it |

(`results/client.md`, "Real sessions of Claude Code on the engine", and "The effort's caps taken out".)
The sessions differ in mode, context and task as well as in effort, so the table shows what each cap
did, not how the efforts compare. With no cap at all, a first reply once thought for all of the 8,192
tokens it was given (269 s) and did nothing; half of the room is the cap now. On five small tasks, the
effort made little difference: all solved at every effort (`results/qwen.md`, "Tasks answered").

## Context: how much it holds, and what that costs

The choices are 32,768 tokens (the launchers' default), 49,152, 65,536, 98,304 and 131,072, and for
Qwen4-35B-A3B's modes 262,144 ("16-bit keys and values", below). In the app the context is "auto" unless chosen:
the longest whose keys and values, full and in 32 bits, fit in 45% of the card, never past 131,072 ([app.md](app.md),
"Defaults from this PC"). The longest reply
Claude Code may ask for is a quarter of the context (`docs/setup.md`, "Contexts").

**A context costs VRAM only as it fills.** A position's keys take their room from the experts in
VRAM only once the context reaches it, so a load holds about 3,500 experts at any size
([architecture.md](architecture.md), "The context").

**What a full context costs, as measured in a real session** (`qwen-lean`, context 131,072, 110
requests): 40.1 tok/s while the context held up to 20,500 tokens, and 24 to 29 tok/s on the last
replies, at 115,000 to 127,000 tokens held (`results/client.md`).

**A stand-in for a full context**, measured on the short code reply with the whole room taken at
load (so as many experts as a full context leaves), but with only 1,414 positions held: it leaves
out what the attention itself adds as positions are held, 0.015 ms a token for every 1,000, 2.0 ms
at 131,000 (`results/qwen-kernels.md`, "A context of up to 131,072 positions"):

| Context | Experts left in VRAM | Written, the short code reply | Slower than the default |
|---|---|---|---|
| 32,768 | 2,748 | 43.2 tok/s | |
| 49,152 | 2,426 | 42.4 | 2% |
| 65,536 | 2,129 | 40.9 | 5% |
| 98,304 | 1,510 | 38.6 | 11% |
| 131,072 | 893 | 34.1 | 21% |

(`results/client.md`, "A choice of context"; one run each, measured before 2026-11-30: read the last column, not the speeds. On a later load, where the driver gave
15.86 GB, a full context held 2,385 experts at 65,536 and 1,142 at 131,072: `results/qwen-kernels.md`,
the fourth pass.)

**Three more costs that grow with the context:**

- **A reply after a long read starts slow**, because the read leaves the prompt's experts in VRAM,
  not the reply's: after a 16,458-token prompt the first 60 tokens were written at 20.2 tok/s with a
  context of 32,768 and 17.1 with 131,072 (`results/qwen-kernels.md`, "A context of up to 131,072").
- **A context read from zero**: the later records read prompts at 109 to 155 tok/s, and the 18,513
  tokens after a compaction at 138.5 tok/s (`results/qwen-read.md`; `results/client.md`). An earlier
  estimate in `results/client.md`, at about 100 tok/s, put 131,072 tokens at 22 minutes; none that
  long was read.
- **A full context**: Claude Code shortens the conversation into a summary and goes on. At 65,536
  that took about nine minutes: a first summary cut at its room after 147 s, a shorter try of
  207 s, then the new context of 18,513 tokens read in 134 s (`results/client.md`, "Real sessions of Claude Code
  on the engine", S7).

**16-bit keys and values** (`KEYHOLE_KV16=1`, part of `qwen-lean`) halve a position's keys: at a full
131,072 context, 2,068 experts in VRAM for 893 and 41.3 tok/s for 34.1; at 32,768 nothing that one
run shows (43.1 for 42.8) (`results/qwen-kernels.md`, "Old positions for less VRAM").

Qwen4-35B-A3B's modes take a context of 262,144 with them, and only so (`app/engine/modes.mjs`).
Its ten attention layers keep 40 KB of keys and values a position in 32 bits: 5.4 GB at 131,072.
A load of `qwen4-35b-q4` at 131,072 used 13.95 GB of a 15.15 GB budget, with 3,000 of its 4,959
experts in VRAM lent the room the keys had not reached yet (its log's load lines). At 262,144 the
keys and values would take 10.7 GB, more than the model's weights leave on a 16 GB card; in 16 bits
they take what 131,072 positions take in 32. The output is then a little further from exact: not
the bits 32-bit keys give. Measured at a context both take (131,072, a prompt of 120,000 tokens of
this repository's text, 250 tokens written, the most likely token): with 16-bit keys and values the
same most likely token at 237 of 249 positions (95.2%) and a mean KL of 8.3e-3 from 32-bit keys,
about half of what the 4-bit experts cost against the 8-bit file; and 89.5 tok/s written where
32-bit keys wrote 80.1, because 16-bit keys took the VRAM of half as many experts by then (VRAM
served 95.1% of the written picks against 87.9%), not because the attention read fewer bytes
([results/qwen4-35b.md](../results/qwen4-35b.md), "16-bit keys and values at 120,000 positions").
Loads of `qwen4-35b-q4` at 262,144 held 4,626 to 4,674 experts in VRAM, and the uncensored copy's
4,833 to 4,997.

## Room left on the GPU for other programs

Every mode loads as many experts into VRAM as the driver's budget allows, less a spare. The
engine alone leaves 0.5 GB, and that is what the gates use; the launch scripts and the app leave
0.6 GB (`KEYHOLE_SPARE_GB`, the app's "Room left on the GPU for other programs").

**Why.** A browser's first seconds with a video page took 1.2 GB of the GPU's memory. Beside an
engine that left 0.5 GB, another program could take 1.07 GB before Windows began to move the
engine's memory out. From then on its tokens stalled while Windows moved memory back and forth:
0.6 s at the first step past it, up to 2.0 s at 2.15 GB taken. Given back, the engine was whole
again in 2 s (`results/qwen-vram.md`).

**What it costs.** The 0.7 GB more hold 254 experts of the 4-bit file fewer in VRAM (134 of the
8-bit file's). The speed written moved less than two runs of the same thing differ: never
waiting, one run each, 3.6% slower at a context of 32,768 and 8.5% faster at 131,072; on the 8-bit
file 11.00 and 11.02 tok/s.
