# A served token against the benchmark's: where the difference goes

**Status:** Two studies (2026-11-26 to 27) of why a served token costs more than the benchmark's: the sampler's draw was the part that lay in the server's path, and it is taken back; the rest of the difference was not found there. The second study, on what a read a token waits for costs, and two trials after it are further down; neither trial is in the engine. Numbers of the day: [now.md](now.md).

In this file: [In short](#in-short) · [What is left of the 3 to 4 ms](#what-is-left-of-the-3-to-4-ms) · [What a read that a token waits for costs](#what-a-read-that-a-token-waits-for-costs-the-drives-own-time-not-the-lines) · [Two trials outside the store](#two-trials-outside-the-store-fewer-moves-a-token-and-an-expert-held-later)

A study of 2026-11-26/27. The question: a real
session's replies through `engine serve` and Claude Code cost 25 to 26 ms a token where the benchmark's rule
says 22 to 24 at the same share of picks from VRAM. Is the difference in the server's path, and what of it
is cheap to take back? Outputs are in `results/cache/qwen-served/` (not shipped) (`run.sh` holds
the `engine run` side). Every number is one run.

## In short

- **On the same text the served path costs what `engine run` costs.** One reply of 1,500 tokens at
  temperature 0, served and run on the same 87 prompt tokens, the hot set pinned: the same text (the same
  shares of picks by tier and stood in for), the server's own part 0.08 ms a token where `run`'s caller
  takes 0.03. Everything else moved by the drive's usual 1 ms between two runs, the server's way the faster.
- **At temperature 1 the draw itself was the cost.** The sampler weighed and sorted every token within 25
  temperatures of the best before keeping the top 20, on the belief that those are "a few hundred". On
  this model's real logits they are 2,407 to 244,866 of 248,320, 103,351 on average over 48 positions of
  thinking. A draw took 4.46 ms on average, 9.85 at most.
- **Taken back, with the same bits.** With top-k the draw now finds the k-th largest logit in one pass and
  weighs and sorts only the tokens near it: 56 us a draw. On the server, on one reply drawn with a fixed
  seed by the old build and the new, the same reply to the token, and the server's part of a token went
  from 3.18 ms to 0.19.
- **What it is worth in a session, by arithmetic:** some 4.5 ms on a token of thinking and 0.4 ms on a
  token of code. Session 7's 91,161 tokens (27% thinking) paid about 137 s of its 2,479 s of writing for
  it, 1.5 ms a token on average, 1 to 2 ms on its long replies. That is about half of the 3 to 4 ms the
  question names. **The rest is not in the server's path** (the first point above):
  this job did not find it; what could be is under "What is left".

## The split of a token

`lab/session.py long` (`KEYHOLE_TIMES=1 KEYHOLE_TURNS=1 WHO=qwen-served bash lab/session.sh qwen long OUT
ENGINE --vram-gb 6.5`): `engine serve` with the launchers' flags (`--ctx 32768 --ram-gb 24 --no-wait 0`), the
hot set pinned at 6.5 GB (2,350 experts) so that two loads hold the same experts, the bakery's page of
`PAGES` as the only message, effort medium (no system turn: the prompt is `<|im_start|>user\n` PAGE
`<|im_end|>\n<|im_start|>assistant\n<think>\n`, 87 tokens), 1,500 tokens at temperature 0, then the same
drawn from the same start (`keyhole_restart`), then one token, before which the server prints the times.
`results/cache/qwen-served/run.sh` renders the same 87 tokens with `engine tokens` and runs `engine run` on
them with the same flags and `--batch 1024`. ms a token; the drawn reply's column is the difference of the
server's two sums (`b1-long.server.log`, `c1-run.txt`):

| | `engine run`, temperature 0 | served, temperature 0 | served, drawn (a different text) |
|---|---|---|---|
| written, tok/s (wall clock) | 33.81 | 35.5 | 33.4 |
| picks from VRAM, RAM, the SSD; stood in for | 56.3, 43.5, 0.2%; 7.0% | 56.3, 43.5, 0.2%; 7.0% | 55.6, 44.2, 0.2%; 7.5% |
| **GPU's clock**: the layers up to their picks | 9.75 | 9.75 | 9.77 |
| their shared and VRAM experts | 2.59 | 2.59 | 2.57 |
| idle until the CPU's sums | 15.01 | 13.62 | 14.82 |
| the output | 1.24 | 1.24 | 1.24 |
| a token | 28.58 | 27.19 | 28.39 |
| **CPU's clock**: the experts that are there | 10.59 (24 us a call, 45.8 an expert) | 10.51 (25, 45.1) | 10.83 |
| waiting for reads | 4.46 | 3.36 | 4.16 |
| **around the layers**: outside the engine (the caller: the sampler, the reader, the stream) | **0.03** | **0.08** | **0.62** |
| the rows | 0.71 | 0.54 | 0.58 |
| the layers | 26.76 | 25.51 | 26.65 |
| the moves; until the logits are in RAM; copying them out | 0.97; 0.34; 0.09 | 0.95; 0.36; 0.09 | 0.97; 0.36; 0.09 |
| a token on the CPU's clock | 29.15 | 27.77 | 29.51 |

- The first two columns are one text: the server's reply and `run`'s have every share of picks the same,
  and two runs with the same hot set write the same text (`results/README.md`). The server's own work, all of it
  in "outside the engine" (the time from a step's return to the next step: the sampler, the second
  `most_likely` for the log's statistic, the reader, the event and its write, the check that the client is
  there), is **0.05 ms a token above `run`'s**. The served run was 1.4 ms a token faster than `run`, in the
  waits for the drive (3.36 ms for 4.46, the rows 0.54 for 0.71): the drive's spread between two runs.
- The drawn reply (50 tokens of thinking, 1,450 of the page's code as its answer) spends **0.62 ms**
  outside the engine: 0.54 more than the same server at temperature 0. Most of it is the draw (below). The
  rest is the stream: the reply at temperature 0 put its code into a call that went out whole at its end,
  the drawn one sent an event a token. After the cure a drawn reply that sends an event a token takes 0.19
  ms outside the engine (below), so the events and the draw's three passes are some 0.1 ms together.
- Not measured: the same at 20,000 tokens of context. Reading 20,000 tokens takes some 145 s, which with
  the load leaves no room in a job for a reply. Nothing the server does a token grows with the context
  (by reading `generate` and the reader); what the context adds to the layers is kbench's 0.015 ms for
  every 1,000 positions (results/qwen-kernels.md).

## The draw

`Sampler::pick` at temperature T with top-k and top-p, as it was: the most likely token, then every token
whose logit is within 25 T of it, each weighed (`exp`), all sorted by weight, the first k kept, top-p over
those, a draw. The comment said the 25 T floor makes the sort "of a few hundred tokens". `kbench argmax`'s
synthetic logits had one in a thousand within reach and timed it at 43 us. Real logits are otherwise:
`engine run ... --tokens 48 --save kept48.bin` (the first 48 tokens of the page's thinking, greedy) and
`kbench argmax kept48.bin` (new: a draw as the server makes it, temperature 1, top-p 0.95, top-k 20, best of 5
on each position, beside the same draw without top-k, which does the work the top-k draw did before):

| | within 25 of the best | a draw, us |
|---|---|---|
| the 48 positions | 2,407 to 244,866, 103,351 on average | |
| weighing and sorting all of them (the draw as it was) | | 4,456 on average, 9,852 at most |
| with top-k 20 now | | 56 on average, 61 at most |

**The change** (`engine/src/sampling.rs`, `kth` and four lines of `pick`): with top-k, one pass over the
logits keeps the k largest of those within the floor (a run of 64 with none above the k-th so far is passed
over at once, as `at_least` does); the floor is raised to 1e-4 T below the k-th largest; what is at or
above it is weighed and sorted as before, and the first k kept. **Why it is the same draw:** a logit more
than 1e-4 T below the k-th largest weighs less than each of the k at or above it whatever the rounding (its
difference from the best is rounded by at most 3e-6 T, a weight by some 1e-16 of itself), so it is not among
the k heaviest; sorting a set that holds the k heaviest by the same order and keeping k gives the same k
tokens in the same order with the same weights, so the same total, the same top-p set and the same token for
the same random number. Without top-k the draw is as it was. A unit test
(`top_k_draws_as_the_whole_sort`) holds it against the draw it replaced, kept in the test: 300 vocabularies
of 1 to 4,000 logits with many ties and neighbouring floats at the k-th, zeros of both signs, infinities and
a NaN, at temperature 1 / top-p 0.95 / top-k 20 and six other settings from T = 0.001 to 40, three draws each.

**On the server** (`lab/session.py drawn`: the page as Claude Code asks for it, its system prompt and three
tools, effort medium, drawn with `seed` 1; the old build is main's `sampling.rs` built in this checkout;
the same flags and pin; `e1-drawn-old.*`, `e2-drawn-new.*`): both wrote the same reply, 64 tokens of
thinking and a call of 39 (the blocks compared equal; the same shares of picks, 26.6% from VRAM after a
first prompt of 1,259 tokens).

| | old | new |
|---|---|---|
| outside the engine, ms a token | 3.18 | 0.19 |
| a token on the CPU's clock | 48.18 | 45.77 |
| written, tok/s | 20.6 | 21.6 |

(The reply is short and its first, so its tok/s is low; the drive's waits read 13.27 and 14.18 ms in the
two runs.)

**What it is worth in a session.** A token of thinking cost some 4.5 ms in the draw (4.46 by kbench on 48
positions of thinking; 4.7 by the old build's drawn reply, 3.1 ms more than temperature 0 on 64 tokens of
thinking and 39 of a call), one of code some 0.4 (the long drawn reply: 0.54 ms more on 1,450 tokens of code
and 50 of thinking). Session 7 wrote 24,416 tokens of thinking and 66,745 others: about 110 + 27 = 137 s of
its 2,479 s of writing, 1.5 ms a token on average; 36.8 tok/s would have been about 39. A long reply of 3,000
tokens that thinks to the cap of effort low (1,024) pays 1.8 ms a token, one of 6,000 1.1 ms. Not run: a
session with the cure.

## What is left of the 3 to 4 ms

Not in the server's path: at temperature 0 the served token and `run`'s are 0.05 ms apart on the same text,
and after the cure the drawn token's caller takes 0.19 ms. What else a real session's tokens have that this job's
do not, with what each would take to settle:

- **The context.** Session 7's long replies ran at 20,000 to 58,000 positions; kbench's 0.015 ms for every
  1,000 positions gives 0.3 to 0.9 ms of it. Not run on the engine here (above).
- **The text.** The rule of 0.5 ms a point of VRAM's share is a fit over session 4's replies, and session 7's
  early replies do not follow it. From the benchmark's 20.0 ms at 78.2% (both switches, the code reply),
  msg_3 wrote 42.3 tok/s at 70.9%, as the rule says, but msg_4 40.3 at 82.9% where the rule says some 56,
  and its five replies at 75 to 83% wrote 38.8 to 41.5 tok/s.
- **The desktop.** Claude Code's terminal draws every streamed piece, Windows Terminal draws on this GPU
  (`results/README.md`: another program drawing on the GPU puts every GPU column some 20% high), and the status
  window reads the whole log every 500 ms (2,799 lines by session 7's end). None was measured: the cheap way
  is `KEYHOLE_TIMES=1` in `code.sh` beside `KEYHOLE_TURNS=1` for one of the real sessions. The server then
  prints, before each prompt, the GPU's clock, the CPU's, and the caller's part (numbers only, into the log):
  a GPU column above this record's 9.75 / 2.59 / 1.24 says the desktop draws on the GPU, a CPU expert above
  45 us says the CPU is shared. That is a decision to make; `code.sh` is not changed here.

## Seen and left

- The server computes `most_likely` a second time a token for its log's statistic (24 us); left.
- At temperature 0, with no tools declared, the model wrote a call of 1,385 tokens (`long`'s first reply);
  a call's value that is not a string by a tool's schema goes out only when complete, so the stream said
  nothing for 38 s. Not this job's; noted.

## Commands

```
MAIN=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)"); C=$MAIN/results/cache
MFLASH=$MAIN/models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf; E=engine/target/release/keyhole-engine.exe
# served, temperature 0 then drawn (b1-long.*): about 125 s
KEYHOLE_TIMES=1 KEYHOLE_TURNS=1 WHO=NAME bash lab/session.sh qwen long OUT $E --vram-gb 6.5
# engine run on the same prompt, and 48 tokens' logits kept (c1-run.txt, kept48.bin): about 110 s
KEPT=results/cache/qwen-served/kept48.bin bash $MAIN/rig.sh NAME 170 bash results/cache/qwen-served/run.sh OUT.txt 1500
# a draw on the kept logits (d1-gates.txt): a second
engine/target/release/kbench.exe argmax results/cache/qwen-served/kept48.bin
# the two builds on one drawn reply (e1-drawn-old.*, e2-drawn-new.*): about 70 s each
KEYHOLE_TIMES=1 KEYHOLE_TURNS=1 WHO=NAME bash lab/session.sh qwen drawn OUT ENGINE.exe --vram-gb 6.5
```

The gates on the change (`d1-gates.txt`, `d2-old-verify.txt`): the unit tests (76 passed), `servecheck` 27 of
27, `verify --still` all 2,208 picks the same, KL 1.3e-9, `f6619eb5c28cdb77`. No control was run.

## Not done, not checked

- A session with the cure (the gain in a session is arithmetic from two replies, above).
- 20,000 tokens or more of context on the served path.
- The desktop as a cause (terminal, status window, GPU drawing): not measured.
- The unit test's temperatures stop at 0.001 and 40; the argument holds for any, the test does not show it.
- After the rebase onto main ee47d25 (since this branch's start: qwen4.rs's loading of two tensors,
  chat.sh, lab and docs) the gates were not run again: none of the changed code is this branch's.


## What a read that a token waits for costs: the drive's own time, not the line's

**Status:** a study of 2026-11-27. Twelve rig jobs, each
run once; outputs and the jobs' scripts in `results/cache/qwen-drive/` (not shipped). Not
repeated. What stays in the engine is the drive's log (below); no rule of the store changed.

**The question.** Never waiting, the release check's session waited 5.73 ms of a 29 ms token for reads (a
real session, by the reading of its timing lines: 3.46 ms a token over 83,730 tokens at 6.0% stood in for). The study of a
reply's waits (`results/qwen-hot.md`, last section) put that on 1.2 waits a token, 4.3 ms a wait, where an expert
alone takes under a ms. The thesis: a waited read is first in the line but finds every thread busy with reads of
experts stood in for and then shares the drive with seven of them; with reads ahead held to the few in flight
that the drive's rate needs, and threads kept for what a token waits for, a wait would cost about a ms.

**In short.**

- **The mechanism is there, the cure is not.** A read asked for now finds all 8 threads at work in 88% of the
  cases and 126 reads in the line, waits 0.39 ms for a thread and then takes 1.72 ms in the drive beside 5.6
  reads ahead (1.07 ms with none beside it). But this drive's rate needs the depth, and a read's time grows with
  it: every rule that made the waited read faster or the next token's experts earlier took more from the reads
  ahead than it gave, and the token then waits for those.
- **A wait is 2.2 ms, and there are 2.1 a token, not 1.2**: 1.25 for an expert asked for now (the layer's
  heaviest missing pick) and 0.88 for experts read ahead that are still on their way. The mode counts an expert
  as held from the moment its read is asked for, so the next token's router picks what the last token stood in
  for, and the token waits for it; the engine's shares count those picks as RAM's.
- **Two regimes.** While a reply stands in for 7 to 9% of its picks, 43 to 50 experts a token are read ahead
  (120 to 138 MB) and the drive is busy 88 to 98%: the token's time there is the drive's time for what is read
  ahead, 5.4 to 9.5 ms a token of it in waits. At 4 to 6% the drive is busy 76 to 88% and a token waits 1.7 to
  2.5 ms.
- **What moves it is not the store's**: fewer reads ahead, or another rule for what counts as held. Two trials
  of that follow this section.

### The measurement

`KEYHOLE_SSD_LOG=FILE` now leaves its file when a server is killed, as every session's is (it was written only
when the store was dropped, so no served session ever had one): the records go to the file where each position
ends. Each read says whether it was asked for now, moved to the front when something waited for it, or waited
for; each wait says for how many slots and reads; each position's end is marked, and `ssdprobe/ssdlog.py` takes
the tokens written one at a time from those (a position whose end is more than 10 ms from its neighbours').

```
MAIN=<the repository>; D=results/cache/qwen-drive      (from the repository's root)
bash $MAIN/rig.sh NAME 170 bash $D/build.sh raw1 raw2 raw3 raw4 raw5 raw6 raw8          # the build; the drive by reads in flight, 2 s each
bash $MAIN/rig.sh NAME 60 ssdprobe/target/release/ssdprobe.exe MFLASH --secs 2 raw8 raw12 raw16 raw24 raw32
[KEYHOLE_NEWEST=1] [KEYHOLE_BEHIND=N] bash $D/session.sh NAME                           # the session, pinned; the switches only at commit 20a147b
python -I ssdprobe/ssdlog.py $D/NAME.ssd                                               # the waits by kind, the drive, by reply
python -I $D/room.py $D/NAME.ssd $PWD/ssdprobe                                         # the waits for a pick apart from those that made room
python -I $D/earned.py $MAIN/results/cache vram=3584                                   # the count of reads ahead that are picked again (no rig)
```

The session is `lab/session.py session` as the launchers serve it (never waiting, effort medium, `--vision`,
`KEYHOLE_TURNS=1 KEYHOLE_TIMES=1`), with **the hot set pinned** (`--vram-gb 9`: 3,255 experts; unpinned it is
3,570) so that every run writes the same text: all four pinned runs wrote the same 1,670 tokens with the same
shares of picks reply by reply, so the stand-ins and the reads asked for now are equal by construction and only
the milliseconds and the waits for experts on their way differ.

**The drive today**, on the model's file, random matrices of 0.92 MB (`ssdprobe rawN`):

| reads in flight | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 12 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GB/s | 1.15 | 2.43 | 3.14 | 3.59 | 3.93 | 4.16 | 4.43 (4.06, 4.54, 4.70) | 4.82 | 4.84 | 4.82 | 4.80 |
| ms a read | 0.80 | 0.76 | 0.88 | 1.03 | 1.17 | 1.33 | 1.66 | 2.29 | 3.05 | | |

`store.rs` said of its 8 readers that expert-sized reads stop getting faster past 3 in flight. Today 3 give
3.14 GB/s and 8 give 4.4 to 4.7, and from 12 on nothing more comes. The comment now says so.

**The session as it is** (`a-today`, 1,670 tokens at 32.4 tok/s, 31.06 ms a token by the log):

| | |
|---|---|
| waits a token; ms waited a token (the engine's own line over replies 1 to 7: 5.41) | 2.13; 4.76 |
| for an expert asked for now: a token; ms each (until its last read had a thread; that read in the drive) | 1.25; 2.23 (0.37; 1.85) |
| for experts on their way: a token; ms each; how long before their read was queued | 0.88; 2.24; a median 51 ms |
| a read asked for now: queued to taken; taken to done | 0.39 ms; 1.72 ms |
| what it finds: threads at work; reads in the line; reads ahead in flight beside it | 7.4 (all 8 in 88%); 126; 5.6 |
| taken to done by the reads ahead beside it: none (3% of them); 1 or 2; 3 to 5; 6 to 8 | 1.07; 1.09; 1.74; 1.75 ms |
| experts a token: asked for now; read ahead | 1.25; 36.4 (104 MB) |
| a read ahead: queued to taken | a median 10.6 ms, 70 ms at the 90th of a hundred |
| the drive: busy; its rate then; 6 to 8 reads in flight | 87% of the writing time; 3.86 GB/s; 76% of the time |

| reply | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| tokens | 110 | 93 | 384 | 140 | 73 | 317 | 264 | 289 |
| stood in for, % | 7.9 | 8.4 | 8.7 | 7.3 | 6.1 | 4.3 | 4.1 | |
| experts read ahead a token | 46.1 | 48.2 | 49.7 | 43.0 | 37.2 | 28.8 | 27.6 | 24.1 |
| the drive busy, % | 96 | 98 | 94 | 88 | 88 | 81 | 79 | 76 |
| waits a token: asked for now; on their way | 1.36; 1.42 | 1.82; 2.12 | 2.01; 2.13 | 2.01; 0.91 | 0.82; 0.14 | 0.85; 0.24 | 0.78; 0.27 | 0.63; 0.03 |
| ms waited a token | 6.56 | 9.20 | 9.45 | 5.35 | 1.77 | 2.33 | 2.49 | 1.65 |
| the same with reads ahead held to 5 | 9.75 | 13.70 | 12.13 | 8.76 | 5.01 | 2.24 | 2.14 | 1.44 |

### The rules tried, each in the same session

The switches were for the study and are gone again (they are at commit `20a147b`: `KEYHOLE_BEHIND=N`: a read
that nothing waits for starts only while nothing is waited for and fewer than N of its kind are in flight;
`KEYHOLE_NEWEST`: the newest read ahead first; and, without a switch, the reads of an expert that RAM pushes out
before a thread has taken them are not made).

| | today | the newest read ahead first | newest first, such reads not made, held back during a wait (N = 8) | held to 5 in flight and held back during a wait |
|---|---|---|---|---|
| ms waited a token | **4.76** | 5.17 | 5.52 | 6.16 |
| the engine's own "waiting for reads", replies 1 to 7 | 5.41 | 4.53, and 1.33 more asking for the admitted | 6.37 | 7.08 |
| waits a token for an expert asked for now; ms each | 1.25; 2.23 | 1.25; 2.17 | 1.25; 2.18 | 1.25; **1.54** |
| for a pick of an expert on its way; ms each | 0.87; 2.24 | 0.67; 2.33 | 1.18; 2.35 | **2.37**; 1.76 |
| to make room (an expert pushed out, its read still in the line, waited for and thrown away) | 0.00 | 0.39; 2.26 | 0.00 (1.70 experts a token left that way, 4.22 reads a token not made) | 0.04 |
| a read ahead, queued to taken: median; 90th | 10.6; 70 ms | 0.70; 13.6 | 0.92; 12.9 | 33.6; 170 |
| reads in the line when a read is asked for now | 126 | 78 | 127 | 260 |
| written, tok/s; ms a token by the log | 32.4; 31.06 | 33.2; 30.35 | 32.8; 30.68 | 32.3; 31.09 |
| the prompts read, s | 46.3 | 51.2 | 52.0 | 47.9 |

- **Reads ahead held to five in flight, the other threads kept for what is waited for** (the thesis's cure): the
  waited read starts at once and takes 1.48 ms, a wait 1.54 ms for 2.23. But five in flight give the drive 3.93
  GB/s where the session's reads ahead take 3.4 to 3.9: they fall behind (260 in the line, queued 64 ms on
  average for 25), and a token waits 2.37 times for experts on their way where it waited 0.87 times. Replies 1 to
  5 wait 2.7 to 4.5 ms a token more, replies 6 to 8 wait 0.1 to 0.35 ms less. Fewer than five would starve them
  further; a waited read is quick only beside two or fewer others, where the drive gives 2.4 GB/s.
- **Reads ahead held back while a read is waited for** does not shorten the wait (2.18 ms for 2.23): the 5.7
  already in flight take their 1.7 ms, and none can be taken back.
- **The newest read ahead first** brings what the last token stood in for sooner (queued to taken a median 0.7
  ms for 10.6), and the picks of experts on their way fall from 0.87 to 0.67 a token. But what sinks is picked
  later after all (its read queued a median 80 to 117 ms before, up to seconds), RAM pushes experts out whose
  read never started, and a prompt's pieces, which ask for their experts in the order pushed, read 10% slower.
- **More readers** would give 4.8 GB/s for 4.4 to 4.7 and 2.3 ms a read for 1.7: not tried in a session.

So the store stays as it is. The gain of the best rule is under zero over the session and 0.1 to 0.35 ms a
token in its cheap half: under the 0.5 ms set beforehand for keeping any of it.

### Do the reads ahead earn their place? (a replay, no rig)

`earned.py`: lab/qstart.py's replay of recorded routing (a piece a layer at a time, 3,584 experts in VRAM, RAM
8,642, exact mode's picks), with a count of what becomes of every expert read into RAM behind a written token:

| of the experts ... | a written token | picked again within 1; 2; 5; 50; 500 written tokens, % | RAM lets go before any pick, % |
|---|---|---|---|
| stood in for and read behind the token: real1 and real2; held-read, qa, chat; the five tuning | 22.1; 21.3; 22.3 | 13.2, 15.4, 20.7, 46.3, 56.3; 14.7, 17.4, 23.9, 53.2, 62.1; 15.8, 18.4, 24.1, 50.1, 58.7 | **43.2; 35.4; 37.9** |
| taken out of VRAM by a move and read back | 7.9; 7.9; 8.0 | 2.6, 3.9, 7.4, 38.2, 69.3; 2.4, 3.6, 6.7, 28.5, 50.2; 2.9, 4.3, 8.1, 34.5, 54.6 | **29.7; 46.5; 39.9** |

More than a third of what is read ahead is never used, 11 to 13 of 30 experts a token. But neither way of
dropping those holds the stand-ins: admitted only at its second miss (`--wanted 2`), every expert that is picked
again (57 to 62% of 22 a token) is stood in for once more, about 12.8 picks a token or 2.7 points on today's 6;
and a read dropped for having waited too long in the line would make what RAM holds depend on the drive's speed
(two runs would no longer write the same), while under today's order a read ahead waits two tokens at most.

### What is kept, and its checks

`engine/src/store.rs`: the log as above, `READERS`' comment; the line and every rule as main has them.
`ssdprobe/ssdlog.py`: reads the log in both forms.

| check | result |
|---|---|
| the unit tests | 83 passed |
| Qwen `verify --still`; with moves | all 2,208 picks, KL 1.3e-9, `f6619eb5c28cdb77`; `17824bbef4fa73ec` |
| gpt-oss: 20b in VRAM; 20b on the CPU; 120b | all 3,840, 3,840 and 864 picks the same; KL 2.4e-7, 2.4e-7, 3.2e-7 |
| exact mode's speed (the `--still` gate's 46 tokens): this build; main's, in one job | 16.96 tok/s, SSD 33.2 ms a token; 16.32, 35.7 |
| the code reply (1,354 tokens read, 200 written, pinned at 9 GB, the same text): main's then this build | read 99.6 and 102.0 tok/s; written 42.99 and 41.73 tok/s; waiting for reads 1.60 and 2.06 ms (0.29 and 0.47 picks a token on their way) |
| the same, this build then main's | read 100.0 and 75.6; written 41.85 and 30.47; waiting 1.93 and 9.90: something else had the drive during main's run |
| the session unpinned, as the launchers run it (3,570 experts in VRAM; 1,264 tokens, another text), this build | 31.0 tok/s; a token waits 2.88 times, 6.70 ms (the engine's line, replies 1 to 7: 7.07): 1.44 for an expert asked for now at 2.35 ms, 1.45 for experts on their way at 2.30 ms; the drive busy 94%, 41.9 experts read ahead a token; the drive's 8-in-flight rate in the two seconds before: 1.16, then 4.12 GB/s |

The store's code differs from main's only where the log is kept (off unless `KEYHOLE_SSD_LOG` is set), so the
1.2 tok/s between the two builds' code replies is the drive's: the same text, the same reads, and 0.29 against
0.47 picks a token that found their expert still on its way. One clean pair does not show that; a
repeat in alternation would.

### Not tested

- Every number is one run. The drive was not ours alone all night: one run of main's lost a quarter of its
  speed to something else on the drive, and one probe saw 1.16 GB/s for a second.
- The lighter weights (`qwen-lean`), which a real session ran; a context past 5,700 positions; replies
  past 384 tokens; the session at temperature 1.
- gpt-oss's speed: only its gates. `lab/sim.py` is unchanged: no tier rule moved, and its clock already models
  one line of eight readers.
- The rules were tried with eight readers only, each in one form: no cap but 5, no cap without holding back,
  holding back alone only together with newest-first.
- No control was run.

## Two trials outside the store: fewer moves a token, and an expert held later

**Status:** the same study, after the section above; seven more rig jobs, each run
once but where said. Nothing of either is in the engine: the first is a flag that exists, the second was a
switch for the trial and is gone again (commits `963e364` and `c53c901`). Not repeated.

**In short.** Neither is something to make a default. **Fewer moves** take reads off the drive and experts out
of VRAM: 4 a token for 8 give a session of short replies 7% (33.3 tok/s for 31.0 and 31.1; its first three
replies 10 to 13%) and cost a long reply 4% (35.8 for 37.4). **An expert held only from the second token after its
read was asked for** changes nothing in what a token waits (4.71 ms for 4.76) and stands in for 0.4 to 1.8 points
more picks: the pick comes a token later and its expert is still on its way; from the fourth token it is worse
on every count.

### The moves a token (`--moves N`; today 8 never waiting)

A move takes a token's pick from RAM into VRAM and reads the expert that leaves VRAM back into RAM: 8 of some
30 reads ahead a token, of which a third to a half are never picked again (the section above). The scripted
session as the launchers run it, **not pinned** (3,570 experts in VRAM at every load; two runs then write the
same text, as the two at 8 show), and the two long replies of `lab/session.py long` (1,500 tokens each, from
the warm-up's start):

```
bash $MAIN/rig.sh NAME 175 bash $D/job.sh NAME [--moves N]              # the session, with the drive's log
WHAT=long bash $MAIN/rig.sh NAME 178 bash $D/job.sh NAME [--moves N]    # the two long replies
python -I $D/moves.py $MAIN/results/cache vram=3584                     # the replay: the same recorded text at 8, 4, 2, 0 moves (no rig)
```

| the session | 8 | 8 again | 4 | 2 |
|---|---|---|---|---|
| tokens written (the texts part in the fourth reply, at 2 in the first) | 1,264 | 1,264 | 1,716 | 1,429 |
| written, tok/s | 31.0 | 31.1 | **33.3** | 33.5 |
| its first three replies, tok/s | 30.2, 30.3, 26.1 | 30.5, 32.2, 26.4 | 33.9, 35.2, 28.8 | 32.1, 33.1, 28.2 |
| VRAM's share of picks, replies 1 to 7, % | 56.2, 68.4, 50.5, 49.2, 57.9, 62.2, 62.5 | the same | 53.1, 68.1, 47.1, 55.4, 57.6, 54.0, 55.1 | 50.9, 67.4, 45.2, 59.0, 57.5, 59.7, 61.3 |
| stood in for, replies 1 to 7, % | 8.0, 8.2, 9.0, 9.2, 5.9, 4.6, 5.3 | the same | 8.0, 7.8, 8.6, 6.0, 5.1, 7.1, 6.2 | 7.4, 7.6, 8.5, 6.2, 5.8, 4.5, 5.0 |
| experts read ahead a token; the drive busy | 41.9; 94% | 41.9; 94% | 36.1; 85% | 31.7; 84% |
| waits a token; ms waited a token | 2.88; 6.70 | 2.95; 6.77 | 2.16; **4.27** | 1.86; 4.10 |
| for an expert asked for now: a token, ms each | 1.44, 2.35 | 1.44, 2.32 | 1.38, 1.94 | 1.28, 2.18 |
| for experts on their way: a token, ms each | 1.45, 2.30 | 1.51, 2.28 | 0.77, 2.05 | 0.58, 2.24 |
| ms waited a token in replies 1 to 3 | 7.76, 9.13, 11.29 | 7.58, 7.63, 11.16 | 3.74, 4.85, 7.32 | 4.57, 6.07, 7.27 |
| the engine's lines, replies 1 to 7, ms a token: waiting for reads; the experts that are there; the moves | 7.07; 10.41; 0.98 | 7.08; 10.29; 0.98 | 4.69; 11.18; 0.59 | 4.54; 11.04; 0.45 |

| two long replies | 8 | 4 |
|---|---|---|
| written, tok/s | **37.5, 37.2** | 35.8, 35.8 |
| VRAM's share of picks; stood in for, % | 62.7, 62.3; 5.9, 6.0 | 56.5, 57.1; 6.3, 6.3 |
| experts read ahead a token; the drive busy | 36.5; 92% | 34.3; 92% |
| waits a token; ms waited a token | 1.57; 3.15 | 1.40; 3.01 |
| the engine's lines, ms a token: waiting for reads; the experts that are there; the moves | 3.16; 9.05 to 9.10; 0.99 | 2.95 to 3.01; 10.27 to 10.34; 0.57 |
| a token on the GPU's clock, ms | 25.7 | 26.8 |

| the replay, the same recorded text | 8 | 4 | 2 | none |
|---|---|---|---|---|
| VRAM's share of written picks, %: real1 and real2; held-read, qa, chat; the five tuning | 64.1; 63.0; 60.5 | 60.3; 58.2; 55.5 | 56.2; 52.4; 50.1 | 15.3; 28.9; 33.3 |
| picks memory lacked, % | 4.73; 4.60; 4.81 | 4.77; 4.56; 4.82 | 4.80; 4.55; 4.86 | 5.79; 4.80; 5.20 |
| experts a written token read back after a move | 7.9 | 4.0 | 2.0 | 0 |

- **Where the drive is the limit, fewer moves win**: in the session's first replies 46 to 51 experts a token
  are read ahead and the drive is at 96 to 99%; with 4 moves a token waits 3.7 to 7.3 ms there for 7.6 to 11.3,
  half as often or less for experts on their way, and writes 10 to 13% faster although VRAM serves 0.3 to 3.4 points fewer
  picks.
- **Where it has room, they lose**: a long reply waits 0.15 ms less and computes 1.3 ms more on the CPU, VRAM's
  share 6 points lower (the replay: 3.8 to 5.0 points over whole sessions, the stand-ins the same).
- **2 moves** give the session nothing over 4 and cost VRAM twice the share.
- So no number is better than 8 everywhere, and the launchers' value should stay. What the two halves suggest
  and nothing here tried: fewer moves only in a reply's first tokens after a read, counted in tokens so that
  runs repeat. The replay can say what that costs VRAM before the rig is asked.

### An expert read behind a token counts as held only from the N-th token after (`KEYHOLE_HELD_AFTER=N`, at commit `963e364`)

The mode counts an expert as held from the moment its read is asked for; the routers' mask says so, the next
token picks it, and if its read has not arrived the token waits: 41% of the session's waits. The switch left
such an expert out of the mask until the N-th step after its read was asked for (by the calls alone, so two
runs still write the same; unset, the mask was what it is). The pinned session of the section above; the
output changes with the switch, so the texts differ:

```
BUILD=1 KEYHOLE_HELD_AFTER=2 bash $MAIN/rig.sh NAME 178 bash $D/job.sh NAME --vram-gb 9
```

| | today | from the 2nd token after | from the 4th |
|---|---|---|---|
| tokens written; tok/s; ms a token by the log | 1,670; 32.4; 31.06 | 1,583; 33.9; 29.68 | 1,728; 28.6; 35.07 |
| stood in for, replies 1 to 7, % | 7.9, 8.4, 8.7, 7.3, 6.1, 4.3, 4.1 | 8.8, 9.9, 9.1, 6.9, 7.9, 4.9, 5.1 | 10.4, 11.1, 12.5, 12.2, 15.2, 6.5, 5.6 |
| VRAM's share, replies 1 to 7, % | 54.8, 65.3, 50.0, 54.5, 63.9, 61.9, 64.6 | 55.1, 64.9, 50.1, 61.5, 62.1, 64.9, 59.1 | 55.9, 65.4, 50.3, 57.0, 38.7, 54.0, 61.2 |
| waits a token; ms waited a token (the engine's line, replies 1 to 7) | 2.13; **4.76** (5.41) | 2.12; **4.71** (5.20) | 3.86; 8.97 (6.19) |
| waits a token for experts on their way; their read queued before, median | 0.88; 51 ms | 0.87; 83 ms | 2.22 |
| those, reply by reply | 1.42, 2.12, 2.13, 0.91, 0.14, 0.24, 0.27, 0.03 | 1.63, 2.45, 1.62, 1.03, 1.03, 0.06, 0.06, 0.04 | 1.29, 2.44, 3.26, 4.70, 3.24, 0.21, 0.17, 0.05 |
| ms waited a token, reply by reply | 6.56, 9.20, 9.45, 5.35, 1.77, 2.33, 2.49, 1.65 | 8.20, 10.51, 7.75, 4.77, 4.54, 1.91, 1.97, 1.29 | 6.53, 10.73, 13.53, 14.93, 12.40, 3.22, 1.78, 2.02 |
| experts read ahead a token; the drive busy | 36.4; 87% | 37.1; 89% | 47.0; 95% |

- **Held a token later, the pick comes a token later.** An expert the router wanted at one token it wants at
  the next two as well; kept out of the mask for one of them, it is picked at the other, and where the waits
  are (the drive busy 94 to 99%; the awaited read was queued a median 83 ms before) it is still on its way:
  0.87 waits a token for 0.88. Where the drive has room they do go (0.06 a token for 0.24 to 0.27), and there
  they were few. The price is paid everywhere: 0.4 to 1.8 points more picks stood in for in six of seven replies.
- **From the fourth token** the session is worse on every count (8.97 ms waited a token, 10 to 15% stood in
  for, 28.6 tok/s): an expert kept from the routers is wanted and stood in for again and again, and more are
  read ahead (47 a token for 36).
- The 1.5 tok/s that the second column has over the first is the text's, not the switch's: its fourth reply is
  195 tokens at 61.5% from VRAM where today's is 140 at 54.5%, and the CPU's experts take 9.99 ms a token for 10.94.
- So the mode's distance from exact with the switch was not run: there is no gain to weigh it against.
- What would take those waits is not deciding by the calls: a pick whose expert has not arrived stood in for,
  which costs about the waits themselves in stand-ins (0.9 picks a token, 0.2 points) and makes two runs differ
  with the drive's speed. Not built; it is a change of the mode's rule and of what the checks rest on.

### Not tested

- Each row is one session but the two at 8 moves; the long replies start from the warm-up's memory, which is
  hard on few moves; no session of a real session's length, no lighter weights.
- 4 moves at a reply's start only; any number between 4 and 8.
- The mode's distance from exact with either trial (the moves do not change the rule, only where experts are).
- No control was run.
