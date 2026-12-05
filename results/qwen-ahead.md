# Reading experts ahead in exact mode: what the router's runners-up know

**In short:** a replay study of 2026-11-27 with a negative answer: the router's runners-up catch some waits but not enough to pay for their reads, and nothing but the recording switch is in the engine (see its "In short" and "Not tried"). Numbers of the day: [now.md](now.md).

**Status:** a study of 2026-11-27. The router's best 64 experts were recorded at every position and layer of four
texts (a switch, `KEYHOLE_SCORES`, that is off unless set and changes no number), then replayed: counts, and a
clock of the drive's idle time. Ten rig jobs in all (a build, recordings, gates, two runs and a probe); every
number is one run or one replay. The recordings are in `results/cache/precache/` (not shipped). Nothing of it is in
the engine but the recording switch.

**The question.** Exact mode computes every expert a token picks and waits for the drive when one is in neither VRAM
nor RAM: about 25 a token in 16 layers, 12 to 16 ms of a 44 ms token (`results/qwen.md`, "Exact mode's SSD part").
The drive is idle most of a token, so there is room to read several experts ahead for every one waited for, if one
knew which. Three ways of knowing lost before (the next layer's router a layer early, the same token's last experts,
other rules for what leaves RAM). Not tried until now: the router's own ranking beyond its ten picks. At every layer
it scores all 512 experts; are the ones just below the cut the ones the next tokens pick, and can reading those that
memory lacks, in the drive's idle time, take the waits away? And do the same scores make a better rule for what RAM
keeps? (`docs/prior-art.md` has prefetching from the next layer's router, trained gates, tables and traces, one to
three layers ahead within a token; reading a layer's runners-up for the tokens after is not among what it found.)

## In short

It catches some, not enough to pay for its reads.

- **The signal is there but weak.** Of the experts ranked 11th and 12th that memory lacks, 4 to 6% are picked at the
  next token, 12 to 15% within 8 and 24 to 29% within 32. Of a token's misses, 26 to 31% were ranked 11th to 20th
  (and not held) at some token of the 8 before. 31 to 33% were not among the 64 best at any of them.
- **With the drive's idle time free, it is worth 10 to 17% fewer waits.** Reading the 11th to 20th (those the text
  has used lately: 33 to 53 reads a token), a token catches 8 to 11 of its 17 to 30 misses. It still waits for
  14.4 to 26.8: the reads ahead push other experts out of RAM, and those are missed in their turn. Exact mode would go
  from 25.2 to 26.2 tok/s on code, 24.9 to 26.2 on prose, 21.1 to 22.0 on the session and 21.5 to 22.7 on the
  model's own reply. That clock is ideal: a read ahead never delays a read that is waited for.
- **The drive takes the gain back.** Charge each layer that waits while reads ahead are in flight what the drive was
  measured to cost (a waited read 1.72 ms beside reads ahead, 1.07 alone: `results/qwen-served.md`), and the
  cheapest row (the 11th and 12th, 3.5 to 3.7 reads ahead a catch) is worth -0.1 to +0.2 tok/s. Anything that reads
  more is slower than no reads ahead (24.2 tok/s for 25.2 on code, 19.3 for 21.1 on the session).
- **Scores as worth, for what RAM keeps, are worth 2% at best** (17.0 reads a token to 16.7 on code).
- **What is missing is still foresight.** Knowing the next token's picks, with the same idle time, would leave 0.3
  to 1.1 waits a token and 34 tok/s, about never-waiting's speed. The runners-up catch up to half the misses, but
  only 16 to 27% of what they read is ever picked, and each wrong read costs an expert that RAM held. What the idea
  needs is a ranking that names most of a token's misses without naming many more experts than it catches; the
  router's names a quarter of them for three to six reads each.
- So nothing was built behind a switch. What a GB of RAM buys could not be measured: the PC had 22.3 to 22.6 GB free
  before a load, and 26 GB was not asked for. The replay says 2.8 to 4.5 fewer waits a token from 24 to 26 GB (1.7 to
  2.6 ms), as much as the best read ahead gives on the ideal clock, and with no reads to pay.

## What was recorded

`engine/src/scores.rs`: with `KEYHOLE_SCORES=FILE`, every step, short run and batch of the model writes for each of
its positions and layers the router's best 64 experts, best first, their logits, the log of the sum of the
exponentials of all 512 logits (so that any expert's share of the softmax is exp(logit - that)), and the GPU's ten
picks. The logits are computed again on the CPU from the layer's h′ as the CPU already receives it, with the routers'
f32 weights (the GPU reads the same values as bf16, which they are; 251 MB of RAM while the switch is on), on 8
threads, after the layer's sums have gone back to the GPU. Nothing the model computes reads them. 408 bytes a position
and layer: 98 MB for 5,000 tokens.

```
MAIN=<the main checkout>; C=$MAIN/results/cache; D=results/cache/precache
KEYHOLE_SCORES=$D/NAME.scores $E run $MFLASH $WARMQ TOKENS.bin --ctx 12288 --ram-gb 24 --learn $D/NAME-picks.bin --tokens 1    # a rig job; 36 to 42 s for 5,000 tokens
KEYHOLE_SCORES=$D/reply.scores $E run $MFLASH $WARMQ $C/qwen-engine/code.bin --ctx 12288 --ram-gb 24 --tokens 1200         # the model's own reply
```

| text | what | tokens | prompt; written (replayed) |
|---|---|---|---|
| python | `lab/sim.py` (`C/qwen-keep/python.bin`, the keep study's held-out code) | 5,000 | 1,000; 4,000 |
| prose | an article of the WikiText-2 test set (`C/qwen-keep/prose.bin`) | 5,000 | 1,000; 4,000 |
| chat | the first 5,000 tokens of the keep study's session in the model's chat format, with tool calls and their results (`C/qwen-keep/chat.bin`) | 5,000 | 1,000; 4,000 |
| reply | the code prompt of record and 1,200 tokens the model wrote after it, exact | 2,554 | 1,354; 1,200 |

The first three were read as prompts (pieces of up to 2,048); the reply's 1,200 tokens were written one at a time.
The routing of a text read as a prompt is the routing of the same text written: exact mode picks the same experts
for the same tokens.

| check | result |
|---|---|
| the CPU's best ten against the GPU's picks (`qahead.py D check`) | the same ten at 99.9992%, 99.9992%, 99.9996%, 99.9992% of (position, layer); where not, a gap of 5e-7 to 7e-7 between the CPU's tenth and eleventh |
| `verify ... --vram-gb 9 --still`, without and with the switch | both: 3,255 experts in VRAM, all 2,208 picks, KL 1.3e-9, `f6619eb5c28cdb77` |
| with the switch: `verify` with moves; `verify --still --batch 46` | `17824bbef4fa73ec`; `f6619eb5c28cdb77`, the same picks and KL |
| the file a step wrote against the file a batch wrote (`--still`, 46 tokens) | the same bytes: the batch path records what the step records |
| `cargo test` | 106 passed; merged with main 7bcb810, 111 passed and the three gates above the same again |

The softmax over 512 is flat: the ten picks hold 14 to 16% of it, ranks 11 to 20 another 6 to 7%, ranks 21 to 64
18%. The 10th has 0.76 to 0.87% on average, the 11th 0.72 to 0.82%, the 20th 0.53 to 0.58%.

## What the ranks say of the next tokens

```
$PYCPU -I lab/qahead.py $D signal python,prose,chat,reply        # 30 s a text, one thread, no rig
```

The holdings are the engine's (below). After each written token: of the experts each layer ranked in a band, the
share memory holds, and of those it does not, the share picked at that layer within so many tokens. Then, of each
written token's misses, the best rank its expert had (while not held) at any of the 8 tokens before.

| ranks | held (python, prose, chat, reply) | not held, a token | picked within 1; 8; 32; 128 tokens: python | prose | chat | reply |
|---|---|---|---|---|---|---|
| 11 to 12 | 90, 89, 86, 86% | 9.5 to 13.5 | 3.9; 12.2; 24.3; 43.7% | 5.9; 14.8; 25.8; 44.0% | 4.8; 14.6; 29.0; 54.0% | 4.2; 14.6; 28.9; 49.1% |
| 13 to 15 | 87, 85, 82, 82% | 19 to 26 | 2.8; 9.6; 20.3; 39.4% | 4.1; 11.2; 21.4; 39.5% | 3.6; 12.0; 25.2; 49.1% | 3.7; 12.3; 25.6; 46.2% |
| 16 to 20 | 82, 79, 77, 77% | 44 to 55 | 1.9; 7.2; 16.3; 34.5% | 2.4; 8.0; 17.0; 34.1% | 2.6; 9.6; 21.3; 44.3% | 2.5; 9.5; 21.5; 41.5% |
| 21 to 32 | 72, 69, 69, 69% | 159 to 180 | 1.0; 4.7; 12.0; 28.3% | 1.2; 5.0; 12.1; 28.0% | 1.5; 6.5; 16.3; 37.3% | 1.5; 6.7; 16.7; 36.1% |
| 33 to 64 | 58, 56, 56, 57% | 650 to 682 | 0.4; 2.5; 7.5; 20.6% | 0.5; 2.6; 7.9; 21.4% | 0.7; 3.8; 11.1; 28.7% | 0.7; 4.0; 11.5; 29.1% |

| of a token's misses, ranked (not held) at one of the 8 tokens before among the best ... | 11 | 12 | 15 | 20 | 32 | 64 | never |
|---|---|---|---|---|---|---|---|
| python (17.0 misses a token) | 3.2% | 6.3% | 14.7% | 26.3% | 45.5% | 68.6% | 31.4% |
| prose (17.5) | 4.1% | 7.9% | 18.1% | 30.8% | 49.2% | 69.5% | 30.5% |
| chat (29.5) | 3.1% | 6.2% | 14.4% | 25.7% | 44.2% | 67.1% | 32.9% |
| reply (28.3) | 3.3% | 6.4% | 15.2% | 27.0% | 45.7% | 68.2% | 31.8% |

- **A runner-up that memory lacks is 20 to 45 times likelier to be picked next than any expert it lacks** (4 to 6%
  against 0.13 to 0.22%: 17 to 30 misses among the 13,374 experts not held), and likelier the nearer the cut. That is
  the model's own foresight, and it is real.
- **But it is short and thin.** Picked at the next token: one in 17 to 26 of the 11th and 12th. Over the 32 tokens an
  expert read ahead stays in RAM, a quarter. Those ranks are 10 to 14 experts a token not held, so reading them all
  names 2 to 4 of the 17 to 29 misses that come; reaching half of the misses needs the 11th to the 32nd, some 230
  experts a token, of which 80 to 90% are not picked within 32 tokens.
- **A third of the misses come from nowhere the router showed.** 30 to 33% were not among a layer's best 64 at any of
  the 8 tokens before. No predictor built from the router's ranking of those tokens can catch them.

## The replay: reads ahead in the drive's idle time

```
$PYCPU -I lab/qahead.py $D replay NAME none,11-12,11-15,11-20,gap0.3,last8,known11-20,future1        # 25 s a row
COST=0.65 $PYCPU -I lab/qahead.py $D replay NAME 11-12,11-15                                          # the drive's measured cost
```

**The holdings** are `lab/qkeep.py`'s `engine`, the store's way as the engine has it: VRAM 2,560 experts, RAM 8,642
(24 GB) kept by worth (uses fading to half in 400 tokens against the time unused), the launchers' warm-up, the prompt's
batch trading each layer's most picked experts into VRAM, then a token at a time with two moves a token whose leavers
are read back into RAM. Without reads ahead it counts what `lab/qkeep.py`'s own replay counts to 0.1 (`bounds`, below).

**The clock.** A token is 29 ms of the GPU's and the CPU's work (18 and 10.4 on the code reply of record), spread
evenly over its 48 layers, plus each layer's wait for the n experts it misses, 0.23 + 0.47 n ms (the fit of
`results/qwen.md`). Reads ahead get only the drive's idle time: in each layer's 0.60 ms the drive delivers experts
at 0.476 ms each (5.8 GB/s, the rate of ten in flight) from a queue in the order asked; the moves' read-backs go
first; idle time is not saved up; a read ahead not served by the end of the next token is dropped. **A read ahead
never delays a read that is waited for**: an ideal, since a read in flight cannot be taken back. A read ahead that
arrives enters RAM as a read-back does (as if just used, with the count it had) in the place of the expert the keep
rule ranks last; an expert still in the queue when it is picked is a miss like any other.

**The predictors**, each asked after a layer's router at a written token, of that layer's experts that memory lacks:

| row | reads ahead |
|---|---|
| 11-12, 11-15, 11-20 | the experts ranked 11th to 12th, 15th, 20th |
| gap0.3 | those of the 11th to 64th whose logit is within 0.3 of the tenth's |
| last8 | each expert's softmax share at ranks 11 to 32, summed and fading to half in 8 tokens: those above 1% |
| known11-20 | the 11th to 20th whose count of uses (the keep rule's, fading in 400 tokens) is at least 0.5: experts the text has used lately |
| future1 | the experts the layer picks at the next token: no engine knows them; the reach of the idle time itself |

Misses a token (waited reads); reads ahead a token; picks they served (caught); reads ahead a catch; the wait; tok/s by
the clock. "none" is the engine as it is.

| row | python | prose | chat | reply |
|---|---|---|---|---|
| none | **17.0**; 0; 0; -; 10.7 ms; **25.2** | **17.6**; 0; 0; -; 11.1 ms; **24.9** | **29.6**; 0; 0; -; 18.3 ms; **21.1** | **28.4**; 0; 0; -; 17.5 ms; **21.5** |
| 11-12 | 15.9; 8.7; 2.4; 3.7; 10.1; 25.6 | 16.3; 9.4; 2.7; 3.5; 10.3; 25.4 | 28.3; 12.6; 3.5; 3.7; 17.5; 21.5 | 26.7; 12.4; 3.5; 3.5; 16.5; 22.0 |
| 11-15 | 15.0; 24.2; 5.3; 4.6; 9.5; 26.0 | 15.0; 25.7; 5.8; 4.4; 9.5; 26.0 | 27.0; 34.3; 7.7; 4.5; 16.7; 21.9 | 24.9; 33.1; 7.7; 4.3; 15.4; 22.5 |
| 11-20 | 14.5; 51.1; 8.2; 6.3; 9.1; 26.2 | 14.5; 52.3; 8.6; 6.1; 9.2; 26.2 | 27.3; 57.3; 9.8; 5.8; 16.8; 21.8 | 24.6; 57.0; 10.2; 5.6; 15.2; 22.6 |
| gap0.3 | 15.0; 53.1; 7.5; 7.1; 9.4; 26.0 | 15.4; 56.6; 7.8; 7.3; 9.7; 25.8 | 27.5; 57.1; 9.2; 6.2; 17.0; 21.8 | 25.6; 57.7; 9.0; 6.4; 15.7; 22.4 |
| last8 | 15.0; 34.6; 5.9; 5.9; 9.4; 26.0 | 15.3; 42.7; 6.5; 6.6; 9.7; 25.9 | 27.0; 51.2; 8.5; 6.0; 16.7; 21.9 | 24.8; 44.7; 8.4; 5.4; 15.3; 22.6 |
| **known11-20** | **14.5**; 33.4; 8.1; 4.1; 9.1; **26.2** | **14.4**; 35.0; 8.6; 4.1; 9.2; **26.2** | **26.8**; 53.0; 11.4; 4.7; 16.5; **22.0** | **24.4**; 47.3; 11.2; 4.2; 15.1; **22.7** |
| future1 (knows the next token) | 0.3; 16.8; 16.8; 1.0; 0.2; 34.3 | 0.3; 17.3; 17.3; 1.0; 0.2; 34.3 | 1.1; 28.9; 28.7; 1.0; 0.7; 33.7 | 0.9; 27.7; 27.7; 1.0; 0.5; 33.9 |

- **The best rows take 10 to 17% of the waits away** (known11-20: 17.0 to 14.5, 17.6 to 14.4, 29.6 to 26.8, 28.4 to
  24.4), 1.6 to 2.5 ms of a token: **+4%, +5%, +4%, +6% tok/s**, with the drive's idle time free.
- **Half of what is caught is paid back in RAM.** known11-20 catches 8 to 11 misses a token and saves 2.5 to 4.0: its
  33 to 53 reads ahead a token, three quarters of them never picked, each push an expert out of RAM, and some of
  those are wanted again before they would have left. Reading more (11-20, gap0.3) catches little more and pushes
  more out; on the session 11-20 does worse than 11-15.
- **A catch comes late**: a median 9 to 14 tokens after its read was asked for, a quarter more than 23 to 36 tokens
  after. The runners-up of a token are not the next token's picks (4 to 6%) so much as the next 32 tokens' (24 to
  29%): what is read ahead is a bet that RAM must hold for dozens of tokens.
- **The idle time itself would do it**: knowing the next token, the same budget leaves 0.3 to 1.1 waits a token, and
  exact mode would run at 34 tok/s. The budget (about 57 reads a token at 5.8 GB/s) is not what is short.

## The drive's own cost, another day's drive, and where reads ahead live

```
COST=0.65 ...; RATE=0.63 ...; FIXED=0.6 EACH=0.72 RATE=0.78 ...; ENTRY=N ...; POOL=N ...      # lab/qahead.py's switches, as above
```

| python unless said: misses; reads ahead; caught; wait; tok/s | 11-12 | 11-15 | 11-20 |
|---|---|---|---|
| the ideal clock (above) | 15.9; 8.7; 2.4; 10.1; 25.6 | 15.0; 24.2; 5.3; 9.5; 26.0 | 14.5; 51.1; 8.2; 9.1; 26.2 |
| **0.65 ms to a layer that waits while reads ahead are queued** | 15.9; 8.7; 2.4; 10.5; **25.3** | 15.0; 24.2; 5.3; 12.3; **24.2** | 14.5; 51.1; 8.2; 15.2; **22.6** |
| the same, prose; chat; reply (none: 24.9; 21.1; 21.5) | 25.1; 21.1; 21.6 | 24.1; 19.3; 19.9 | |
| reads ahead at 0.63 ms (4.4 GB/s, the drive of `results/qwen-served.md`) | 25.6 | 26.0 | 26.0 (42.4 reads ahead) |
| the drive of this day (`ssdprobe`, below: 0.6 + 0.72 n, reads ahead at 0.78 ms); python, chat (none: 20.7, 16.2) | 21.2, 16.6 | 21.7, 16.9 | known11-20: 21.8, 16.7 |
| a read ahead enters RAM as unused for 20 tokens (0: as a read-back) | | 15.3; 25.5; 3.8; 9.7; 25.9 | 15.0; 53.7; 5.5; 9.5; 26.0 |
| reads ahead in a room of their own, 432 experts out of RAM's 8,642 (none: 18.9 misses, 24.5 tok/s) | | 15.2; 24.8; 3.7; 9.6; 25.9 | 15.1; 53.4; 3.9; 9.5; 26.0 |
| the same, 1,296 experts (none: 23.4 misses, 23.0 tok/s) | | 16.1; 23.9; 7.3; 10.1; 25.6 | 15.3; 50.7; 8.0; 9.6; 25.9 |

- **With what the drive costs, the gain is gone.** A read ahead in flight cannot be taken back, and a waited read
  beside reads ahead was measured at 1.72 ms where it takes 1.07 alone (`results/qwen-served.md`, a session of the
  mode that never waits). Charged that, the cheapest row (11-12, 9 to 13 reads ahead a token) is worth -0.1 to +0.2
  tok/s, and every row that reads more is slower than none, by up to 10%. Reading ahead on the next layer's router
  lost the same way (`results/qwen.md`).
- **A slower drive changes nothing**: at 4.4 GB/s the idle time still holds 42 reads ahead a token, and on this
  day's drive, half as fast, the ideal gain is the same share (+4 to +5%) of a slower token.
- **Where they live does not help**: entering RAM less protected keeps fewer of the right ones (5.5 caught for 8.2);
  a room of their own takes its size out of what RAM keeps (432 experts: 1.9 more misses before any read ahead) and
  gives no more back.

## Scores as worth: what RAM keeps

```
$PYCPU -I lab/qahead.py $D replay python w11-20x0.25,w11-20x0.5,w11-20x1,w11-32x0.25,w11-12x1,w11-20x0.5fresh,11-15+w11-20x0.5
```

An expert the router ranks 11th to 20th (or 32nd, or 12th) at a layer counts a quarter, a half or a whole use in the
keep rule's count; "fresh": its time unused starts again too. No reads ahead.

| python: misses a token (keep rule: 17.03) | w11-20 ×0.25 | ×0.5 | ×1 | w11-32 ×0.25 | w11-12 ×1 | w11-20 ×0.5, fresh | 11-15 read ahead and w11-20 ×0.5 |
|---|---|---|---|---|---|---|---|
| | 16.77 | 16.90 | 17.23 | 17.33 | **16.73** | 16.90 | 15.25 (11-15 alone: 14.98) |

**1.8% fewer reads at best**, 0.14 ms a token, and worse as the runners-up weigh more. An expert that keeps being
ranked just below the cut is not an expert that will be picked: its count is the wrong thing to raise. The nearest
published rule, SMoE's eviction by average activation score (`docs/prior-art.md`), was not replayed as such.

## The bounds, and what a GB of RAM buys

```
$PYCPU -I lab/qahead.py $D bounds python,prose,chat,reply      # lab/qkeep.py's replay: the keep rule; the rule that knows the future
$PYCPU -I lab/qahead.py $D ram python,prose,chat,reply         # the holdings at 20, 24, 26 and 28 GB
KEYHOLE_TIMES=1 $E run $MFLASH $WARMQ $C/qwen-engine/code.bin --tokens 250 --ctx 32768 --ram-gb 24     # a rig job; the PC's free RAM read first, and 26 only with 27 free
ssdprobe/target/release/ssdprobe.exe $MFLASH --ram-gb 4 --secs 3 one each2 each3 each5 layer
```

| reads a token written | python | prose | chat | reply | mean |
|---|---|---|---|---|---|
| this file's holdings, no reads ahead | 17.03 | 17.56 | 29.64 | 28.39 | 23.2 |
| `lab/qkeep.py`'s replay, the keep rule | 16.97 | 17.51 | 29.51 | 28.30 | 23.1 |
| the rule that knows the future (no reads ahead) | 8.15 | 8.60 | 13.70 | 14.26 | 11.2 |
| the best read ahead (known11-20, ideal clock) | 14.49 | 14.41 | 26.79 | 24.36 | 20.0 |
| this file's holdings with RAM of 20; 26; 28 GB (24: the first row) | 24.2; 14.2; 11.8 | 24.9; 14.6; 12.0 | 40.6; 25.2; 21.4 | 37.3; 24.8; 21.5 | 31.8; 19.7; 16.6 |

The runners-up close a quarter of the distance between the keep rule and the rule that knows the future (23.2 to
20.0 of 23.2 to 11.2), and only with the drive's idle time given free; the keep study's best rule closed a quarter too
(`results/qwen-keep.md`).

**What a GB of RAM buys exact mode, measured:** 26 GB could not be asked for. Before each load the PC had 22.3 and
22.6 GB free (Windows and everything else running beside the rig), and even 24 GB was locked only after 5.6 s of
asking. At 24 GB, the code prompt and 250 tokens written (exact, the hot set not pinned): 3,206 experts in VRAM,
8,642 in RAM (locked); **19.93 tok/s, 20.9 experts read a token, 23.3 ms a token waiting for reads**, 49.8 ms a token
in all. That wait is twice what the fit says for 21 misses (13 ms): the drive gave 2.10 GB/s to one expert and 3.55 to
ten that day (`ssdprobe`: 1.31 ms one, 2.06 two, 2.88 three, 4.24 five, 7.78 ten), where it gave 4 and 5.8 on
2026-11-25. By the replay, 2 GB more take 2.8 to 4.5 waits a token away (1.4 to 2.2 a GB; 1.7 to 2.6 ms of a token
at the fit's 0.47 ms an expert, +4.5 to +6% tok/s), and the next 2 GB another 2.4 to 3.8: the same as the best read
ahead on the ideal clock, without its reads.

## Not tried

- **The engine build.** It was to be built only if the replay said it catches enough to matter, and it does not: +4
  to 6% on an ideal clock, nothing or less on the drive's.
- **Other foresight from the scores**: a pick's score falling over tokens before it leaves the ten (for what RAM
  keeps), and the indexer's choice of earlier positions. Both were to come after the runners-up and scores as worth
  were answered; the signal table bounds anything built from the router's ranking of the last 8 tokens: a third of
  the misses were not among the 64 best at any of them.
- **A schedule that keeps reads ahead out of the way of waited ones** better than the ideal clock assumes: none can
  do better than that clock, which already gives them only idle time at no cost.
- **Never waiting with the runners-up**: there a read ahead would lower the stand-ins, not the waits; not replayed.
- Two moves a token only; VRAM's moves were not given the scores. One warm-up; prompts of 1,000 (reply: 1,354).
- The clock knows no cost of a read ahead beyond the drive's: no CPU, no memory traffic, no thread of the store.
- No control was run.
