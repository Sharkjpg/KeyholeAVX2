# Which experts RAM should keep on Qwen3.8-Flash-Next, and what the warm-up file is worth

**Status:** A replay of recorded routing (2026-11-25) of which experts RAM should keep, and of what the warm-up file is worth: counts only, no engine change, no clock. Its last section says the router's runners-up were tested afterwards and gave at best 1.8% fewer reads ([qwen-ahead.md](qwen-ahead.md)). Numbers of the day: [now.md](now.md).

**Status:** research in the lab, 2026-11-25. The self-check and three
rows of the main table were run again (today's rule, the recommended one, the bound: the same to the
digit on all seven texts) and the two rules with the engine's read-back (held out 27.1 and
23.3); the other tables are of one run. Replay of
recorded routing: counts, no clock, no engine change. Every "ms" below is a count times
0.47 ms a read (`results/qwen.md`, "Exact mode's SSD part"): computed, never measured.

**In short.** A rule that needs two numbers an expert beats today's (the one unused the
longest leaves) by 14% of the reads on texts it was not tuned on: 27.8 reads a token to
23.9, about 1.8 ms of a token. The rule that knows the future would read 12.4. Nothing
tried closes more of that gap, and the reasons are below: the gap is foresight, not a
better rule. The warm-up file is worth less than half a read a token of what is written,
whatever its kind or length; it shows only while the first prompt is read.

## What was replayed

```
C=<the repository>/results/cache        PYCPU=<the repository>/.venv/Scripts/python
$PYCPU lab/qkeep_texts.py MFLASH $C/qwen-keep                                   # a rig job: the five texts, cut into tokens by the engine
$E run MFLASH $C/qwen-engine/warm-wiki-1200.bin $C/qwen-keep/NAME.bin --tokens 1 --ctx 16384 --learn $C/qwen-keep/NAME-picks.bin     # a rig job a text, about 57 s for 5,000 tokens
$E run MFLASH $C/qwen-engine/warm-wiki-1200.bin $C/qwen-engine/code.bin --tokens 1200 --ctx 8192 --ram-gb 24 --learn $C/qwen-keep/reply-picks.bin
$PYCPU lab/qkeep.py                                                             # the self-check, no data needed
$PYCPU lab/qkeep.py $C rules|tune|sizes|learned|why|nowait|starts|lengths|same  # the tables below; no rig, one thread, a few minutes each
```

| text | what | tokens | set |
|---|---|---|---|
| wiki | the lab's exact pass over the encyclopedia article (the only one with weights) | 2,150 | tuning |
| rust | `engine/src/store.rs` | 5,000 | tuning |
| doc | `docs/qwen4exp.md` | 5,000 | tuning |
| python | `lab/sim.py` | 5,000 | held out |
| prose | another article of the WikiText-2 test set (Olmec colossal heads) | 5,000 | held out |
| chat | a session in the model's chat format: a system prompt with four tools, questions, calls of Read, Grep and Bash, their results (a shell script, lines of a document, Rust, Python), answers | 10,000 | held out |
| reply | the 1,354-token code prompt of record and the 1,200 tokens the model wrote after it | 2,555 | held out |

Nine rig jobs in all. The texts are the repository's files as they were at 3de276c (some
have changed since): the token files and the recorded picks in `C/qwen-keep` are the
record. The two numbers of the recommended rule (`tune`) and the learned rules' weights
were chosen on the tuning texts alone. "Held out" holds for those numbers, not for the
choice of the rule's form: while the forms were explored, every one was replayed on all
seven texts and the held-out counts were seen. The order of the forms is the same on
both sets.

The setting is `lab/qtiers.py`'s `run` with `bulk` and `moves=2`: VRAM 2,560 experts, RAM
8,642 (24 GB); the tiers start from the launchers' warm-up; the first 1,000 tokens of a
text are a prompt read as one batch, after which each layer's most picked experts trade
into VRAM; the rest is written a token at a time with up to two moves into VRAM a token.
A rule sees the warm-up and the prompt as tokens too. On today's rule the replay gives
`qtiers.py`'s counts (`same`; wiki: 23.25 reads a token for its 23.3, VRAM 53.6% for 53.6%;
the first 3,000 tokens of python 19.37 for 19.4; reply 33.45 for 33.5), and the engine
itself counted 29.5 reads a token on the run that wrote `reply` (with more experts in VRAM
than the replay's 2,560).

## Reads from the SSD a token written, by rule and text

```
$PYCPU lab/qkeep.py $C rules learned
```

| which expert leaves RAM | wiki | rust | doc | **tuning** | python | prose | chat | reply | **held out** |
|---|---|---|---|---|---|---|---|---|---|
| the one unused the longest (**today**) | 23.2 | 25.5 | 17.0 | **21.9** | 21.0 | 22.4 | 34.1 | 33.4 | **27.8** |
| the same, a newly read one counted as 100 tokens unused | 21.9 | 24.2 | 16.5 | 20.8 | 19.9 | 21.1 | 32.1 | 30.9 | 26.0 |
| the one whose second last use is oldest (LRU-2) | 25.6 | 26.9 | 18.9 | 23.8 | 21.3 | 23.9 | 36.5 | 34.3 | 29.0 |
| 2Q, a quarter for newcomers (a tenth) | 23.7 | 26.8 | 18.4 | 23.0 (22.6) | 22.0 | 22.9 | 35.9 | 33.8 | 28.7 (27.8) |
| LIRS, 1% for long gaps (10%) | 24.3 | 25.9 | 18.5 | 22.9 (20.9) | 20.8 | 23.0 | 36.0 | 34.2 | 28.5 (26.0) |
| ARC | 23.3 | 26.0 | 17.7 | 22.3 | 21.6 | 23.4 | 34.8 | 34.1 | 28.5 |
| LFU with dynamic aging | 22.4 | 23.8 | 16.1 | 20.7 | 19.9 | 19.9 | 35.5 | 30.8 | 26.5 |
| LeCaR | 22.4 | 23.8 | 16.4 | 20.9 | 19.4 | 21.2 | 32.9 | 32.2 | 26.4 |
| S3-FIFO | 21.1 | 23.8 | 16.0 | 20.3 | 18.9 | 19.9 | 32.4 | 30.5 | 25.4 |
| the one whose uses, fading to half in 100 tokens, sum to least (LRFU) | 20.9 | 23.2 | 15.9 | 20.0 | 18.9 | 19.8 | 32.2 | 30.0 | 25.3 |
| the same, fading in 400 tokens | 28.3 | 25.6 | 17.3 | 23.7 | 20.2 | 20.9 | 40.4 | 34.7 | 29.1 |
| **uses fading in 400 tokens, against the time unused (recommended)** | 20.2 | 21.9 | 14.9 | **19.0** | 17.8 | 18.4 | 30.5 | 28.9 | **23.9** |
| the same, each use counted by its pick's weight | 20.2 | 21.8 | 14.8 | 18.9 | 17.7 | 18.3 | 30.5 | 28.9 | 23.9 |
| learned on seven of an expert's own numbers | 21.0 | 21.6 | 14.9 | 19.2 | 17.7 | 18.3 | 30.6 | 29.4 | 24.0 |
| learned, and its use smoothed through the co-use of other texts | 20.8 | 21.5 | 14.7 | 19.0 | 17.5 | 18.3 | 30.0 | 29.0 | 23.7 |
| **the one needed furthest ahead (knows the future)** | 10.1 | 11.5 | 8.2 | **9.9** | 9.5 | 9.9 | 14.9 | 15.4 | **12.4** |

- **The recommended rule reads 14% less than today's on held-out text** (27.8 to 23.9: 3.9
  reads, 1.8 ms a token; by text 11 to 18%) and 13% less on the texts it was tuned on
  (21.9 to 19.0). At 21.5 tok/s a token is 46.5 ms: 22.4 tok/s, if the count is all.
- **It holds across kinds of text**: code, a technical document, prose, a session with
  tool calls, and the model's own writing all gain, the tuning set no more than the rest.
- **The literature's rules gain half of that or nothing.** The best of them here are the
  simplest: LRFU and S3-FIFO (9%), a penalty for newcomers (6%). ARC, 2Q, LIRS and LRU-2,
  made for scans and for blocks used once, do not help or hurt.
- **The bound is 55% below today's rule** (12.4: 7.2 ms a token). The best rule recovers a
  quarter of that distance.

## The rule, its state and its work

Keep for every expert a count of its uses in which a use counts 1 and fades to half in 400
tokens, and the token of its last use. An expert's worth is

    (1 + count)^2 / (1 + tokens since its last use)

and of RAM's experts the one worth least leaves; a newly read expert is scored like any
other, so one that came for a single pick may be the next to go. (In the script:
log2(1 + count) - 0.5 log2(1 + unused), the same order.) `lab/qkeep.py`'s `Faded`.

- **State:** two numbers an expert, 24,576 experts: under 200 KB. `tiers.rs`'s `Recent` is
  this count already (with a half-life of 32 tokens, for the moves): a second one of 400.
- **Work:** a pick adds 1 and stores the token (480 a token). Once a token, at its start:
  the worth of RAM's 8,642 experts, one multiplication and one division each, and the
  lowest few dozen in order as that token's victims, skipping any the token has used by
  then. The store today scans every slot for the oldest at each read, 25 times a token;
  this is one scan a token. Deterministic if ties go to the lower expert number.
- **How the two numbers were chosen** (`tune`, tuning texts only, mean reads): half-lives
  100, 200, 400, 800, 1,600 with the best power each: 20.2, 19.4, **19.0**, 19.1, 19.2;
  at 400 the powers 0.125, 0.25, 0.5, 1: 20.4, 19.2, **19.0**, 19.4. Flat near the choice.
- **What the replay simplifies:** it lets experts go at the end of a token, as many as the
  token read; the engine would name them at the token's start. A victim picked again in
  the same token is then a read: under 0.1 a token by the comparison with `qtiers.py`
  above, which lets an expert go at each read.

## Other prompts, less RAM, and the moves

```
$PYCPU lab/qkeep.py $C sizes
```

| mean of the texts long enough | today | recommended | knows the future |
|---|---|---|---|
| RAM 8,642 (24 GB), a prompt of 500 tokens | 23.8 | 20.5 | 10.7 |
| a prompt of 1,000 | 25.2 | 21.8 | 11.4 |
| a prompt of 3,000 | 25.6 | 21.7 | 11.7 |
| RAM 7,201 (20 GB), a prompt of 500 | 32.5 | 28.2 | 14.7 |
| a prompt of 1,000 | 33.9 | 29.6 | 15.5 |
| a prompt of 3,000 | 34.4 | 29.5 | 16.0 |

- The gain is 13 to 15% at every prompt length and at both sizes of RAM.
- **Moves do not change the reads; they change who computes.** Without moves and with two
  a token, today's rule reads 25.4 and 25.2 a token (only `chat`, whose prompt is a system
  prompt unlike what follows, gains: 38.8 to 34.1), while VRAM's share of the picks
  written rises from 40 to 54% (wiki), 29 to 61% (python), 18 to 48% (chat), 46 to 55%
  (reply).
- **The engine on main (2d39154) reads the expert a move takes out of VRAM back into RAM;
  `qtiers.py` lets it leave memory.** Replayed the engine's way (prompt 1,000): today's
  rule 24.6, the recommended 21.2. The gain is the same.

## Why the bound is out of reach

```
$PYCPU lab/qkeep.py $C why learned
```

| | wiki | python | chat |
|---|---|---|---|
| today's rule; the bound | 23.2; 10.1 | 21.0; 9.5 | 34.1; 14.9 |
| experts never used before, a token | 2.4 | 0.4 | 0.1 |
| the 11,202 experts most used over what is written, held throughout | 22.8 | 19.6 | 50.9 |
| today's victims were last used, tokens before (quartiles) | 138, 163, 198 | 168, 197, 226 | 100, 118, 135 |
| the bound's victims are needed again in, tokens (quartiles); or never | 443, 552, 676; 75% | 558, 748, 1,102; 34% | 348, 507, 819; 10% |
| a use is followed by another within 1, 10, 100, 400 tokens | 34, 64, 92, 98% | 33, 69, 92, 98% | 27, 61, 91, 98% |
| picks read, of those outside VRAM, by place among the ten: first, fifth, tenth (today) | 4.3, 8.8, 17.1% | 5.8, 9.3, 16.9% | 7.6, 12.1, 19.7% |
| the same under the bound | 1.4, 3.5, 8.2% | 1.9, 3.9, 8.3% | 2.8, 5.0, 9.4% |

- **It is not new experts**: 0.1 to 2.4 reads a token are of experts the text never used
  before. Nearly every read is of an expert RAM held and let go.
- **It is not knowing which experts a text uses most.** The best fixed set, chosen with
  hindsight, reads as much as today's rule or far more. What matters is when, not which.
- **The bound keeps an expert three to four times as long.** Today's rule drops what was
  idle for 100 to 230 tokens; the bound drops what will be idle for the next 350 to 1,100.
  To do that it must tell, among experts idle for 150 tokens, the two in five that will
  not return within 400 from the three that will. From an expert's own past (seven numbers:
  time unused, the use before, counts fading at four rates) a learned rule orders them
  with an area under the curve of 0.80, where time unused alone gives 0.76 and the best
  single count 0.80; adding the picks' weights, visits, use in other texts or the co-use
  of other texts gives 0.80 to 0.81. The past is used up at about that point.
- **Who returns is decided at the router's cut.** The picks read are the light ones: a
  layer's tenth pick is read three to four times as often as its first, under the bound
  too. The
  router is flat around the cut (`results/qwen.md`: the eleventh expert would carry 0.75%
  where the tenth carries 0.83%), so whether a rarely used expert makes the ten at a given
  token is close to a draw that only the token itself settles.
- The literature says the same of its own traces: learned rules built to imitate the
  bound stay well above it (`docs/prior-art.md`, LRB and Hawkeye).

## Tried, and no better

| idea | held out, reads a token (recommended: 23.9) |
|---|---|
| a use counted by the weight of its pick (its place among the ten, kept in every trace) | 23.9 |
| learned on seven of an expert's own numbers (logistic, "returns within 400 tokens") | 24.0 |
| and its picks' mean place, and uses by weight | 24.0 |
| and visits (returns after 50 idle tokens), their fading count, uses this visit | 25.4: orders the rows better, replays worse |
| and its use in other texts (a prior, from the warm-up and the tuning texts) | 23.8 |
| and its recent use smoothed through the 32 main directions of co-use in other texts | 23.7 |
| a count fading in 400 tokens alone, the longer memory without the time unused | 29.1 |
| a rule per layer | not tried: today's reads are even over the layers, 0.4 to 0.6 a layer a token on wiki and rust (seen in an exploration that is not in the script) |

A prior and co-use are worth 0.1 to 0.2 reads a token for a table of 24,576 by 32 numbers
that would have to be made per model: not worth it.

## Never waiting

```
$PYCPU lab/qkeep.py $C nowait
```

There a pick memory lacks is stood in for, so the same count is distance from exact. On
the one text with recorded weights (wiki, a prompt of 1,000):

| | picks stood in for, a token | of all picks | of a layer's weight |
|---|---|---|---|
| today's rule | 23.2 | 4.84% | 3.80% |
| recommended | 20.2 | 4.21% | 3.21% |
| the same, a use counted by its weight | 20.2 | 4.20% | 3.15% |
| knows the future | 10.1 | 2.10% | 1.58% |

An eighth fewer stand-ins and a sixth less weight lost, for the same change. Counting by
weight ("a cache that counts weight", an earlier list's item 13) adds almost nothing: the
picks missed are light already. What that does to the output is for the mode's own check
(`run --save`, `run --follow`) to say.

## What the warm-up file is worth

```
$PYCPU lab/qkeep.py $C starts lengths
```

Each held-out text (of `chat` its first 5,000 tokens) from four starts: the launchers'
article; a recording of the text's own kind from another file (code for code: `rust`;
prose: the lab's article; conversation: the session's later 5,000 tokens); and a mixed
one, equal parts of code, document, prose and conversation in runs of 50 tokens by turns,
never the text itself. Mean of the four texts, today's rule:

| prompt | start | reads a token, first 250 written | first 1,000 | VRAM's share, first 250 | first 1,000 | while the prompt is read: reads a token | experts its batch trades into VRAM |
|---|---|---|---|---|---|---|---|
| 50 tokens | the article, 1,200 tokens (today) | 31.2 | 27.1 | 48.8% | 49.9% | 73.2 | 1,783 |
| | its own kind, up to 5,000 | 30.7 | 27.1 | 50.0% | 50.6% | 62.0 | 1,438 |
| | mixed, 5,000 | 30.6 | 27.1 | 49.1% | 50.0% | 60.9 | 1,443 |
| | mixed, 20,000 | 30.5 | 27.1 | 49.1% | 50.1% | 58.1 | 1,678 |
| 500 tokens | the article | 29.5 | 26.4 | 53.7% | 51.2% | 36.8 | 2,110 |
| | its own kind | 29.1 | 26.3 | 54.0% | 51.5% | 32.7 | 1,563 |
| | mixed, 5,000 | 28.8 | 26.2 | 53.7% | 51.3% | 33.6 | 1,723 |
| | mixed, 20,000 | 29.0 | 26.2 | 53.7% | 51.4% | 34.3 | 1,836 |
| 3,000 tokens (reply: 1,354) | the article | 27.4 | 27.1 | 56.0% | 57.1% | 30.7 | 2,243 |
| | its own kind | 27.3 | 27.0 | 56.1% | 57.3% | 26.2 | 1,133 |
| | mixed, 5,000 | 27.1 | 27.0 | 55.7% | 56.9% | 28.0 | 1,556 |
| | mixed, 20,000 | 27.3 | 27.0 | 55.7% | 56.9% | 28.6 | 1,521 |

- **A start of the right kind is not worth a read a token of what is written**: at most
  0.7 over the first 250 tokens, nothing over the first 1,000, at any prompt length; and
  VRAM's share moves by a point at most. The prompt washes the start out, a short one
  too: its batch trades 1,100 to 2,200 experts into VRAM by its own counts, two more move
  a token, and RAM turns over in 150 tokens.
- **It shows while the first prompt is read**: 10 to 15% fewer reads (30.7 to 26.2 a token
  of a long prompt, counted a token at a time; a batch reads an expert once for all its
  positions, so fewer in the engine) and a third to a half fewer trades into VRAM. That is
  the time before the first token of a session, once.
- **Length does not matter, nor mixed against one per kind**: mixed warm-ups of 300 to
  20,000 tokens give 26.8 to 27.3 reads over the first 250 after a long prompt and 30.1 to
  31.4 after 50 tokens; the differences between kinds are of that size. If a file is
  made for the first prompt's sake, one mixed file of 5,000 tokens is enough.
- **The recordings are warm-up files as they are**: `--learn` writes what `WARM` reads
  (`tiers.rs`'s `Trace`: four u32, then the picks as u16), which is how the article's was
  made. A mixed one: `$PYCPU lab/qkeep.py warm OUT.bin A-picks.bin B-picks.bin ...` (equal
  parts in runs of 50 tokens by turns, so that the file's last tokens, which RAM starts
  with, are of every kind; `A-picks.bin:FIRST:TOKENS` takes a part).
- **A caution for the recommended rule**: its counts start from the warm-up, and after a
  prompt of 50 tokens they mislead it for a while: 35.3 reads over the first 250 tokens
  where today's rule reads 31.2 (27.6 and 27.1 over 1,000); from 500 tokens of prompt on
  it is ahead (28.7 for 29.5, 25.6 for 27.4). In the engine the counts should start with
  the conversation, not with the warm-up: not replayed.

## What the engine does not record, and what is not done

- **The router's scores beyond the ten picks.** `--learn` keeps the picks, in order of
  weight. Whether an expert that nearly made the ten (the eleventh to the thirtieth) is
  one that returns could not be tested: a trace of each layer's thirty best experts would
  allow it. It is the one source of knowledge left that the picks do not hold. (Tested since, with the router's
  best 64 recorded: as worth in this rule, 1.8% fewer reads at best; `results/qwen-ahead.md`.)
- The engine's batch leaves RAM otherwise than the replay's prompt does (of each layer
  its 158 most picked experts of the last batch, `cpu_layer`); by the table above, how RAM
  starts is gone within 150 tokens.
- Not built, not measured on the rig: every number is a replay's count.
- One conversation, written by hand around real files, and one text the model wrote
  itself; no recorded session of Claude Code.
- The rules of the literature follow their papers' summaries (`docs/prior-art.md` says how
  each was checked), not their authors' code.
