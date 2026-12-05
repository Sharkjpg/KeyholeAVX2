# Which experts VRAM should hold when Qwen3.8-Flash-Next writes in a session, and with what warm-up it should start

**In short:** a series of replay studies of 2026-11-26 on which experts VRAM should hold in a Qwen3.8-Flash-Next session and what a reply finds in memory when it starts; counts of recorded routing, nothing timed on the rig. Three studies follow the first (co-activation, the start of a reply, what its start waits for), and each ends in its own verdict. Where the rig measured what was built from it, see [qwen.md](qwen.md). Numbers of the day: [now.md](now.md).

Main sections: [The recommendation](#the-recommendation) · [The warm-up](#the-warm-up) · [Co-activation](#co-activation-would-knowing-which-experts-are-picked-together-put-more-of-a-reply-in-vram) · [What a reply finds when it starts](#what-a-reply-finds-in-memory-when-it-starts-and-what-could-be-put-there) · [What its start waits for](#what-a-replys-start-waits-for-and-ram-kept-through-a-read)

**Status:** research in the lab, 2026-11-26. Replay of recorded routing: counts,
no clock, no engine change. The table's first rows were run twice on the sessions held
out (`lab/qhot.py C rules 1 held`: the log byte for byte) and nothing else; what
the rig says of the recommendation is in `results/qwen.md` once it is built. Every "ms" and
"s" below is a count times a constant (8 us a pick served from VRAM, 47 from RAM, 470 for
an expert read from the SSD: `results/qwen.md`; 22 us a pick outside VRAM while a prompt
is read and 150 us an expert moved: below): computed, never measured.

**In short.** It is how many experts a written token may move, not what is counted. On
sessions held out, VRAM serves 28.6% of the written picks never waiting (a step moves
nothing there), 41.3% exact (2 moves a token) and **50.0% with 8 moves a token** under
today's rule unchanged; on the real session 16.4%, 47.5% and 57.0%. At 8 moves
the written-first rule (written uses first in a piece) adds 1.5 points and takes a third of
VRAM's share away from reading; a rule that counts written uses by kind (thinking,
answers, calls) adds 1.4. Only with its counts seeded from a warm-up of what the model
wrote in other sessions does that rule gain more: 54.6 to 56.6%, and the first reply 54.5
to 60.5% for 46.7, while a session of another kind than the warm-up loses 6 to 10 points.
The bound, a hot set chosen with hindsight for each reply, is 61.1%. Two later studies
(the last two sections): a table of which experts are picked together adds 0.3 points at 8
moves; VRAM set where a reply begins, by counts of each kind's uses, gives a reply's first
50 tokens 14 points on the real sessions and a short reply 3 to 4.

## What was replayed

```
C=<the repository>/results/cache   H=$C/qwen-hot   PYCPU=<the repository>/.venv/Scripts/python   E=the engine (8c98bf4 or later: no engine code on this branch)
$PYCPU -I lab/qhot_sessions.py serve MFLASH WARMQ $H/NAME.json NAME 120 --ctx 32768 --ram-gb 24 --no-wait 0     # a rig job: the model writes session NAME
$PYCPU -I lab/qhot_sessions.py qa $C/tasks/qwen/serve5-flash-exact.jsonl $C/tasks/qwen/dev.json high $H/qa.json
$PYCPU -I lab/qhot_sessions.py tokens MFLASH $H NAME=$H/NAME.json ... real1=RECORD.jsonl chat=$C/qwen-keep/chat.bin   # a rig job: tokens and kinds
$E run MFLASH WARMQ $H/NAME.bin --tokens 1 --ctx 16384 --ram-gb 24 --learn $H/NAME-picks.bin                      # a rig job a session
$PYCPU -I lab/qhot.py                                                    # the self-check, no data needed
$PYCPU -I lab/qhot.py $C rules [1|2] [tuning|held] [lru] | tune [1|2|3] tuning | kinds past slots | starts [nowait] | lengths    # the tables; rig jobs of 30 to 100 s, one thread
```

| session | what | tokens | read | written: thinking, answers, calls | replies | set |
|---|---|---|---|---|---|---|
| write-py | the model, asked for a small Python program with tests | 3,159 | 1,535 | 552, 9, 1,063 | 9 | tuning |
| write-web | the model, asked for a one-file web page (cut off in its second reply) | 2,797 | 1,356 | 887, 15, 539 | 2 | tuning |
| rust-read | the model, asked about `engine/src/tiers.rs` and for a change | 4,624 | 3,890 | 230, 6, 498 | 6 | tuning |
| py-fix | the model, asked about `lab/same.py` and for a change | 3,235 | 1,965 | 700, 15, 555 | 7 | tuning |
| shell-doc | the model, asked about `rig.sh` and for a change | 4,341 | 3,142 | 948, 14, 237 | 4 | tuning |
| real1 | **a real session** of Claude Code on this engine, rebuilt | 14,639 | 1,946 | 1,766, 4,444, 6,483 | 11 | held out |
| real2 | real2, one request | 1,497 | 1,390 | 19, 29, 59 | 1 | held out |
| held-read | the model, asked about `engine/src/sampling.rs` and for a test | 4,331 | 3,125 | 1,001, 6, 199 | 5 | held out |
| qa | five yardstick tasks (arithmetic, words, sorting, counting, dates) as the model answered them at effort high, as one chat without tools | 3,379 | 530 | 2,684, 165, 0 | 5 | held out |
| chat | the keep study's hand-built session (its replies are a person's) | 10,000 | 8,965 | 215, 561, 259 | 10 | held out |

- **What I chose and why.** The six sessions the model wrote went through `engine serve` as
  Claude Code talks to it: the system prompt and the three tools (Bash, Edit, Read) of a
  `--bare` session (`C/client/tune-default/001.json`), over `/v1/messages`, never waiting as
  the launcher runs it, the model file's sampling. The tools are answered from this
  repository and nothing is run or changed: Read gives a file's lines (160 at most), Edit
  says whether the old string is there, Bash answers `ls`, `cat`, `grep` from the files and
  a write with no output. One rig job of 120 s a session (load 18 s, the first prompt 15 s,
  then 60 to 85 s of replies at 22 to 27 tok/s), one more to record it: 700 to 1,600
  written tokens a session, which is all a job gives. They are short and their replies are
  short; the real session's replies are 231 to 4,096 tokens.
- **The two real sessions** are rebuilt from Claude Code's own records. Only token ids, kinds and picks were kept, in `$H`, which git
  ignores; no text of them is in the repository. The rebuild writes 12,693 and 107 tokens
  where the server's log counts 12,694 and 107; each prompt is 61 to 99 tokens longer than
  the server's (the recorded system prompt is not the one those sessions had). The first
  session used Bash 7 times and Edit twice, the second Bash once.
- **Written and read.** A token is written if it stands between the template's `<think>`
  and the turn's end; all else is read (kinds: thinking up to `</think>`, a call from
  `<tool_call>`, an answer between). Rendered as `engine/src/qwen.rs` renders a request.
- **Tuning and held out.** The constants of the rule by kind were chosen on the tuning
  sessions (`tune`). The forms were explored on write-py; before that I had looked at the
  real session and at `chat` under four rules, which is where the weight of the moves
  first showed, and the length of the warm-up was looked at on the held-out sessions. The
  order of the rows is the same on both sets.

**The replay** (`lab/qhot.py`; its self-check replays today's rule against `tiers.rs`
written out one expert at a time; `Qwen4::trade` and its call of `tiers::bulk` are the
same on main 90820ae, merged here). VRAM 2,560 experts, RAM 8,642, as the keep study; the
tiers start from the launchers' warm-up, which fixes a layer's slots (`Qwen4::open`). A
request's new tokens go in pieces of up to 1,024: in each layer `tiers::bulk` by the
piece's picks, the moves made before the layer's experts are computed where qwen4.rs
makes them before (`AGAIN`); a piece of up to 8 tokens goes as a step. A written token is
computed where the experts are, then `tiers::trades` moves up to N of its own picks by
`Recent`; the leaver is read back into RAM. Not replayed: the two prompts the server ran
again whole in the real session (the server's work has that), and never waiting's
stand-ins (the picks are exact mode's).

## VRAM's share of the written picks, by rule and session

```
$PYCPU -I lab/qhot.py $C rules tuning          $PYCPU -I lab/qhot.py $C rules 1 held          $PYCPU -I lab/qhot.py $C rules 2 held
```

| | write-py | write-web | rust-read | py-fix | shell-doc | **tuning** | real1 | real2 | held-read | qa | chat | **held out** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| today, never waiting: a piece by its picks, a step moves nothing | 30.8 | 21.1 | 31.8 | 34.9 | 35.6 | **30.8** | 16.4 | 26.7 | 29.1 | 41.4 | 29.3 | **28.6** |
| today, exact: the same, 2 moves a token by recent uses | 43.6 | 38.7 | 37.8 | 44.7 | 45.5 | **42.1** | 47.5 | 31.1 | 38.0 | 56.4 | 33.4 | **41.3** |
| today's rule, 4 moves a token | 48.9 | 45.6 | 41.6 | 48.1 | 49.4 | 46.7 | 52.9 | 34.8 | 42.4 | 61.5 | 36.3 | 45.6 |
| **today's rule, 8 moves a token (recommended)** | 53.5 | 52.8 | 45.6 | 51.1 | 52.4 | **51.1** | 57.0 | 39.9 | 46.7 | 65.3 | 41.0 | **50.0** |
| written first: written uses first in a piece, never fading; 2 moves | 47.6 | 43.5 | 50.4 | 51.0 | 43.6 | 47.2 | 50.0 | 31.1 | 42.2 | 53.6 | 41.4 | 43.7 |
| written first, 8 moves | 54.5 | 53.5 | 52.2 | 53.5 | 52.6 | 53.3 | 57.0 | 39.9 | 49.5 | 63.6 | 47.8 | 51.5 |
| by kind, no moves: VRAM set where the kind changes | 41.8 | 31.3 | 49.9 | 49.9 | 31.2 | 40.8 | 34.0 | 35.2 | 33.5 | 34.0 | 39.0 | 35.1 |
| by kind, 2 moves | 49.7 | 44.1 | 51.7 | 52.5 | 45.0 | 48.6 | 51.3 | 37.4 | 43.3 | 52.5 | 42.5 | 45.4 |
| by kind, 8 moves | 55.7 | 53.7 | 54.0 | 56.1 | 52.6 | 54.4 | 56.7 | 41.6 | 49.6 | 60.5 | 48.4 | 51.4 |
| by kind, at most 512 experts set at once, 8 moves | 55.1 | 53.7 | 52.3 | 55.5 | 52.6 | 53.8 | 56.8 | 40.2 | 48.0 | 62.2 | 46.9 | 50.8 |
| by kind, 8 moves, seeded from what the tuning sessions wrote (`starts`) | | | | | | | 56.7 | 57.2 | 51.3 | 55.6 | 52.2 | 54.6 |
| the same, 1,000 tokens of it (`lengths`) | | | | | | | 57.1 | 60.5 | 52.6 | 59.6 | 53.2 | 56.6 |
| **bound: the hot set chosen with hindsight for each reply** | 61.7 | 50.4 | 62.8 | 61.7 | 58.1 | **58.9** | 54.9 | 64.3 | 54.6 | 67.6 | 64.0 | **61.1** |
| **bound: chosen once for the session** | 50.6 | 48.4 | 56.2 | 55.0 | 49.9 | **52.0** | 46.3 | 64.3 | 47.4 | 53.1 | 48.1 | **51.8** |

The means of the other counts (tuning; held out). RAM by the rule about to be the
engine's (uses fading in 400 tokens against the time unused):

| | each reply's first 50 tokens, % | the read tokens' picks, % | experts read from the SSD a written token | computed ms a written token, exact | experts set at once a reply (of those RAM lacked) | computed s of a held-out session: read, written, set |
|---|---|---|---|---|---|---|
| today, never waiting | 32.5; 34.0 | 52.3; 56.2 | 29.6; 33.4 | (17.2 never waiting, from the share) | | 15.3, 111.0, 0 |
| today, exact (2 moves) | 37.6; 37.0 | 52.3; 56.3 | 29.2; 32.7 | 27.33; 28.96 | | 15.3, 91.8, 0 |
| today's rule, 4 moves | 40.7; 39.0 | 52.2; 56.4 | 29.3; 32.6 | 26.79; 28.41 | | 15.3, 89.0, 0 |
| **today's rule, 8 moves** | **44.2; 42.0** | 52.2; 56.5 | 29.4; 32.5 | **26.65; 28.12** (13.2 + 1.2 never waiting) | | **15.3, 88.1, 0** |
| written first, 2 moves | 45.6; 36.1 | 41.4; 37.0 | 29.5; 32.5 | 26.48; 28.44 | | 23.5, 90.4, 0 |
| written first, 8 moves | 48.8; 41.2 | 41.6; 37.2 | 29.8; 32.4 | 26.38; 27.81 | | 23.2, 88.1, 0 |
| by kind, no moves | 46.2; 39.7 | 52.2; 56.4 | 29.0; 32.7 | | 1,352 (104); 2,015 (288) | 15.3, 100.4, 3.3 |
| by kind, 2 moves | 47.5; 41.4 | 52.2; 56.4 | 28.8; 32.4 | 25.93; 28.06 | 1,193 (105); 1,850 (351) | 15.3, 89.5, 3.5 |
| by kind, 8 moves | 50.0; 44.4 | 52.2; 56.5 | 28.5; 32.2 | 25.51; 27.57 | 1,067 (118); 1,720 (414) | 15.3, 86.7, 3.7 |
| by kind, at most 512 set at once, 8 moves | 48.6; 43.8 | 52.2; 56.5 | 28.5; 32.5 | 25.63; 27.79 | 734 (65); 846 (195) | 15.3, 86.9, 1.7 |
| bound for each reply (once for the session) | 63.0 (53.2); 57.3 (47.0) | | | | | |

- **The moves are the lever.** Under today's rule the tuning sessions give 30.8, 38.2, 42.1,
  46.7, 51.1, 54.5% at 0, 1, 2, 4, 8, 16 moves a token and the held-out ones 28.6, 41.3,
  45.6, 50.0 at 0, 2, 4, 8: every held-out session gains 7.6 to 9.5 points from 2 to 8 (the
  tuning ones 6.4 to 14.1), and 12 to 41 from none to 8. The launchers run never waiting, where a step moved nothing: VRAM served
  16.4% of what was written, a hot set left by a tool result of 20 to 200 tokens and never
  corrected through replies of 231 to 4,096.
- **What is counted hardly matters once the moves are there.** At 8 moves the written-first rule
  and the rule by kind are 1.5 and 1.4 points above today's on held-out sessions (2.2 and
  3.3 on tuning), and every score tried for a step is within half a point (below).
- **The first 50 tokens of a reply stay the slowest**: 42.0% at 8 moves (37.0 at 2); by kind
  44.4, the bound 57.3.
- **Reads from the SSD do not move** (32.2 to 33.4 a token on held-out, whatever VRAM
  does): as the keep study found, the moves change who computes, not what is read.
- **The bound** is 11 points above the recommended row. A dynamic rule can pass the bound
  chosen once for the session (57.0 for 46.3 on the real session).

## The recommendation

**Build this (two lines of `engine/src/qwen4.rs`, nothing else):**

1. **A step moves experts when never waiting too.** In `Qwen4::trade` the early return is
   `if self.still || self.moves == 0 || self.no_wait`: drop `|| self.no_wait`. What is
   counted (`Recent`, every token's picks, fading to half in 32 tokens), which experts may
   come (the token's own picks that RAM holds), which leaves (its layer's VRAM expert used
   least lately, if the lead is more than 2 uses), and the read-back of the leaver stay.
2. **`MOVES = 8`** (it is 2; 8 is what the hand-off's memory holds, `MOVED`). `--moves N`
   stays the switch.

A piece trades as today (`tiers::bulk` by its own picks): nothing is taken from reading.
No new state, no new constant: 8 was the best of 0, 1, 2, 4, 8, 16 on the tuning sessions
by the computed seconds with a move counted in full (241.1, 231.8, 227.7, 224.0, **222.9**,
225.4 s for the five sessions; at 16 a token makes 14.7 moves and they cost more than they
serve).

**What it gains** (held-out means; the real session in brackets):

| | VRAM's share of the written picks | computed ms of a written token's experts |
|---|---|---|
| never waiting, today | 28.6% (16.4) | 17.2 (19.5) |
| never waiting, 8 moves | 50.0% (57.0) | 13.2 (11.9), and up to 1.2 for the moves |
| exact, today | 41.3% (47.5) | 28.96 (25.71), of which 32.7 reads at 0.47 |
| exact, 8 moves | 50.0% (57.0) | 28.12 (24.54), the same reads |

Never waiting that is 2.8 to 4.0 ms of a token (6.4 to 7.6 on the real session, which ran
at 37 to 45 ms a token), exact 0.8 with the moves counted in full (1.2 on the real session)
and 1.7 if they hide behind the output. A move is 0.15 ms of the CPU (qwen4.rs) made while the GPU computes the
output (1.3 ms), so eight may cost a token little; the computed figures charge them whole.
Each move also reads the leaver back from the SSD without waiting: 8 reads a token beside
the 32 an exact token waits for, and never waiting the drive is idle. **Not known from a
replay:** what the moves do to never waiting's output (the leaver is out of memory until
its read-back lands; the mode's own check, `run --save` then `--follow`, says), and
whether 8 moves and their read-backs fit behind the output on the rig. The engine's runs
measured 0 to 4 moves on replies that continue their prompt, where VRAM already served
63%: no gain there is what this replay would predict.

**The second step, if the first tokens of a reply are wanted faster: the rule by kind,
seeded.** Not recommended before the first is measured; it is cost-neutral in computed
time and it can lose. As replayed (`Rule(kind=True, hp=1000, hs=100, g=2.0, lend=True)`):

- **Counted**, for every expert, four numbers: `short`, its uses by written tokens, each 1,
  fading to half in 100 written tokens; and `kind[k]` for k = thinking, answers, calls,
  its uses by written tokens of that kind, fading to half in 1,000 tokens of that kind.
  Read tokens count nowhere. The kind is the server's reader's state: thinking from the
  reply's start to `</think>`, a call from `<tool_call>`, an answer between.
- **Score** while kind k is written: `short + 0.2 * kind[k]` (0.2 = g * 100 / 1,000 with
  g = 2: the two counts as rates, the kind's weighted twice).
- **A step** moves up to 8 of the token's picks by that score in place of `Recent`: same
  candidates, same victim rule, lead 2.
- **A piece** trades by its own picks as today.
- **VRAM is set at once** when a reply begins (kind thinking; after the request's last
  piece), when `<tool_call>` is about to be written, and when 8 tokens of an answer are
  written: in every layer, the experts outside VRAM in order of score trade with those
  inside in reverse order while the lead is more than 2 (`tiers::bulk` on the score). The
  leavers are read back, not waited for. A cap of 512 experts, the largest leads first,
  halves the setting for 0.6 points.
- **Seeded** from the warm-up: `kind[k]` starts as the warm-up's picks by its tokens of kind
  k, times min(1, 1,443 / their number) (1,443 = 1,000 / ln 2, what the count's memory
  holds). **The engine cannot do that today**: `tiers::Trace` holds picks only and
  `Qwen4::open` uses the warm-up for `plan` alone. It would need the kind of every warm-up
  token (a file of one byte a token beside WARM.bin, as `lab/qhot.py warm` writes) and
  the three counts filled from it at `open`.
- **Constants**, on the tuning sessions at 8 moves (`tune 3`): share and setting rise
  together, the computed seconds stay within 1.2% (222.5 to 225.2 s), so the choice is the
  middle of each range: g 0.5, 1, 2, 4, 8: 53.4, 53.8, **54.4**, 55.1, 55.7%; the kind's
  half-life 250, 500, 1,000, 2,000, never: 56.0, 55.1, **54.4**, 53.9, 53.0; the written
  uses' 32, 50, 100, 200: 53.9, 54.3, **54.4**, 54.0.
- **What it gains** on held-out sessions at 8 moves: unseeded 51.4% for today's 50.0 (first
  50 tokens 44.4 for 42.0); seeded from 1,000 written tokens 56.6 (the first reply 60.5 for
  46.7). It sets 850 to 1,700 experts a reply (150 us each, 470 more for the 200 to 400
  RAM lacks): 1.7 to 3.7 s of a session whose written tokens it shortens by 1.2 to 1.4 s.
  Without moves at all it serves 35.1% unseeded and 41.9% seeded where today's serves 28.6.
- **Where it loses**: the Q&A session (60.5 for 65.3 unseeded; 55.6 to 59.6 seeded), whose
  five replies think about five different things: counts of earlier thinking displace
  what the last tokens used.

## The size of the hot set (afterwards)

```
$PYCPU -I lab/qhot.py $C sizes held          # a rig job of 100 s, one thread
```

Today's rule, the sessions held out, VRAM's share of the written picks (and of each
reply's first 50 tokens) by how many experts VRAM holds:

| experts in VRAM | a step moves nothing | 8 moves a token |
|---|---|---|
| 2,560 (the replay's; the engine holds 2,680) | 28.6% (34.0) | 50.0% (42.0) |
| 3,072: 1.4 GB more | 32.1% (37.6) | 53.7% (45.6) |
| 3,328: 2.1 GB more | 33.7% (39.3) | 55.4% (47.2) |
| 4,096: 4.2 GB more | 38.4% (43.9) | 60.1% (51.7) |

Room freed in VRAM is a weak lever beside the moves: 512 experts more are 3.7 points,
about 0.7 ms of a token at 39 us a pick moved from the CPU; the moves are 21 points at
any size. Real1: 57.0, 61.0, 62.7, 67.3% at 8 moves.

## What the kinds share, and what the past knows

```
$PYCPU -I lab/qhot.py $C kinds past slots
```

The hot set chosen with hindsight for a session's tokens of one kind (rows) serves this
share of the picks of its tokens of another (columns), mean of the ten sessions:

| chosen for | read | thinking | answers | calls | all written | first 50 of replies |
|---|---|---|---|---|---|---|
| what is read | 44.5 | 16.7 | 18.5 | 23.2 | 19.8 | 18.6 |
| thinking | 16.7 | 59.9 | 28.5 | 24.2 | 42.9 | 51.0 |
| answers | 15.9 | 27.2 | 61.3 | 28.6 | 36.9 | 22.0 |
| calls | 19.6 | 24.9 | 31.0 | 60.4 | 39.0 | 36.6 |
| all written | 19.5 | 49.9 | 43.7 | 45.5 | 51.9 | 48.6 |
| the article (the launchers' warm-up) | 14.9 | 8.3 | 9.4 | 10.4 | 9.2 | 9.1 |

- **What the model reads and what it writes use different experts**: the best hot set for
  the read tokens serves 19.8% of the written picks, the best for the written 51.9%.
- **So do the kinds of what it writes**: a set for thinking serves 60% of thinking and 24
  to 29% of calls and answers. On the real session 57.1 against 17.0 and 22.2.
- **Thinking carries over between coding sessions, the rest less**: the set chosen on what
  the other tuning sessions wrote, by kind, serves a session's thinking at 51.6% (tuning),
  50.0 (the real session), 39.2 (held-read), 44.7 (chat) and 12.6 (qa); its calls at 46.0,
  29.6, 57.5, 46.0; one set for all written tokens serves 40.9% (tuning) and 31.6
  (held out: 24.5, 46.9, 37.5, 14.6, 34.3).

**Why the bound is out of reach.** Of the picks of every reply but a session's first, the
share a hot set serves that was chosen on:

| | the reply itself (the bound) | the reply before | all written before | all written before, a set for each kind | the reply's own first 50 tokens |
|---|---|---|---|---|---|
| the five tuning sessions | 49.1 to 62.2 | 27.9 to 50.5 | 28.7 to 50.9 | 34.3 to 56.7 | 37.8 to 54.0 |
| real1 | 54.1 | 35.9 | 39.9 | 42.9 | 25.0 |
| held-read | 53.6 | 33.2 | 32.1 | 37.8 | 39.4 |
| qa | 69.1 | 32.5 | 37.2 | 37.5 | 53.2 |
| chat | 63.6 | 33.0 | 37.6 | 45.6 | 53.8 |

The past, used as well as hindsight allows, serves 34 to 57%; the reply itself 49 to 69.
The 5 to 32 points between are experts this reply uses and no earlier one did as much:
only moves made while it is written reach them, and they come after the picks they would
have served. On the real session a reply's first 50 tokens say little about the rest
(25.0%): the reply thinks, then writes code.

**A layer's slots** need not follow what is written: the two bounds with the article's
slots (34 to 69 a layer) are 61.1 and 51.8% on held-out sessions, with 54 in every layer
61.7 and 52.5, with the slots what the tuning sessions wrote would give 61.1 and 52.1.

## The warm-up

```
$PYCPU -I lab/qhot.py $C warm $H/warm-written.bin 100000        # 6,268 written tokens of the five tuning sessions, runs of 50 by turns; and warm-written-kinds.bin
$PYCPU -I lab/qhot.py $C warm $H/warm-written-1000.bin 1000     # the first 200 of each: thinking 459, answers 39, calls 502
$PYCPU -I lab/qhot.py $C starts        $PYCPU -I lab/qhot.py $C lengths        $PYCPU -I lab/qhot.py $C starts nowait
```

Both candidates are in `results/cache/qwen-hot/`, in the format the
engine reads (`lab/qkeep.py`'s `write`), each with a `-kinds.bin` of one byte a token.
Held-out sessions, 8 moves a token, VRAM's share of the written picks over the first
reply, the first three, the session:

| start | rule | real1 | real2 | held-read | qa | chat | **mean: first reply, first three, session** |
|---|---|---|---|---|---|---|---|
| the article (the launchers') | today's | 62.7 | 39.9 | 38.0 | 55.4 | 35.2 | **46.2, 50.4, 50.0** |
| what the tuning sessions wrote, 6,268 tokens | today's | 62.2 | 40.4 | 38.3 | 55.6 | 36.8 | 46.7, 50.6, 50.3 |
| the article | by kind, seeded from it | 56.9 | 18.6 | 21.2 | 45.9 | 17.3 | 32.0, 36.6, 39.8 |
| what the tuning sessions wrote | by kind, not seeded | 61.1 | 42.2 | 40.2 | 55.9 | 37.2 | 47.3, 51.3, 51.7 |
| the same | **by kind, seeded** | 61.6 | 57.2 | 57.6 | 41.0 | 55.4 | **54.5, 55.4, 54.6** |
| the same, its kinds not told | by kind, seeded | 59.9 | 51.3 | 53.5 | 45.0 | 50.3 | 52.0, 52.4, 51.9 |
| what the two write sessions wrote, 3,065 | by kind, seeded | 61.6 | 56.2 | 52.5 | 40.4 | 47.7 | 51.7, 53.9, 53.5 |
| what the three read sessions wrote, 3,203 | by kind, seeded | 61.5 | 54.8 | 58.9 | 40.8 | 58.1 | 54.8, 55.4, 54.4 |

(the columns of the sessions are the first reply.)

- **Under today's rule, also with 8 moves, the warm-up file does not matter**: half a point
  (46.2 to 46.7 over the first reply). The first prompt's pieces set VRAM by their own
  picks, whatever it held. A file of written text is worth making only with a rule that
  keeps counts from it.
- **Seeded, the first reply of a coding session gains 17 to 19 points** (real2, held-read,
  chat: 40.4, 38.3, 36.8 to 57.2, 57.6, 55.4), the real session nothing (its first reply
  is 4,096 tokens: the moves do it), and **the Q&A session loses 14.6** (55.6 to 41.0): a
  warm-up made of coding sessions does not serve another kind of session, it harms it.
  Seeded with the article the same rule loses 14 points everywhere.
- **How many written tokens**: seeded with 250, 500, 1,000, 2,000, 3,934, 6,268 tokens (equal
  parts of the five sessions from their starts) the first reply is served 57.6, 60.0,
  **60.5**, 58.7, 55.2, 54.5% and the session 54.6, 55.9, **56.6**, 56.1, 54.7, 54.6. 500 to
  1,000 are enough, and more is not better: a short file is a weak seed (its counts are
  small), which the Q&A session shows (its first reply 53.1, 52.4, 51.4, 45.5, 41.2, 41.0).
  This choice was looked at on the held-out sessions.
- **Never waiting without moves** (`starts nowait`): today's rule 22.5% over the first reply
  and 28.6 over the session; by kind unseeded 29.7 and 35.1; seeded with the 6,268 tokens
  40.5 and 41.9 (the Q&A session 9.4 and 29.9).

## What reading costs

The CPU's part of a read token is what its picks outside VRAM cost: in the four recordings
whose logs I kept (`$H/rec-*.log`: prompts at 106 to 125 tok/s) the engine's own clock
gives 5.0, 5.6, 6.1 and 4.5 ms of CPU experts a token with 52.1, 45.7, 46.5 and 57.8% of
the picks in VRAM: 21.7, 21.5, 23.8, 22.2 us a pick outside it. Hence 22 us.

| | VRAM's share of the read tokens' picks, tuning; held out | computed s of reading: the five tuning sessions; a held-out session |
|---|---|---|
| today's rule, any moves; by kind (a piece trades as today) | 52.2; 56.5 | 58.8; 15.3 |
| written first, a written use worth 8 of a piece's picks, fading in 2,000 (`tune 1`) | 47.7 | 65.5 |
| written first: written uses first, never fading | 41.5; 37.1 | 76.8; 23.5 |
| a piece trades nothing (`tune 1`) | 19.2 | 101.5 |

Protecting written experts from a piece buys 2 points of the written picks at 8 moves
(53.3 for 51.1 on tuning) and costs reading 31%: 18 s more read for 1.6 s less written on
the tuning sessions, 7.9 s for none on a held-out one. That is why the recommended piece
is today's, and why the rule by kind lets a piece take VRAM and sets it again for the
reply (with its sets at a change of kind 1,067 to 1,720 experts a reply, 118 to 414 of
them not in RAM).

## Tried, and no better

| idea (tuning sessions unless said) | VRAM's share of the written picks, % (today's rule at 8 moves: 51.1) |
|---|---|
| a step's lead 0.5 or 1 instead of 2 | 51.1, 51.1 |
| a read token's picks not counted in a step's `Recent` | 51.2 |
| a step by written uses alone, fading in 32 or 100 tokens | 51.4, 51.6 |
| a step by the keep study's worth (count against time unused) | 51.5: better for RAM, no better for VRAM |
| by kind without setting VRAM at once (the score alone) | 51.7 |
| one kind: every written token counted alike, VRAM set as a reply begins | 52.2 |
| setting at most 32, 128, 512 experts at once (all: 54.4) | 52.0, 52.6, 53.8 |
| written first, lent VRAM while a piece is read | 51.8, and 1,006 experts set a reply |
| 16 moves a token | 54.5, and 225.4 computed s for 222.9 |
| the written-first rule on the real session | each reply's first 50 tokens 23.3% for today's 36.2 at 2 moves: counts of all that was written are mostly code, and a reply begins with thinking |
| slots a layer by what is written | the bounds move by 0.0 to 0.7 points |
| a warm-up of written text under today's rule | 0.3 points |

## A finding on the side: RAM's rule in sessions

The main tables keep RAM by the rule the keep study recommends, as planned. For
the written tokens of sessions it reads as much as today's rule (`rules 1 held lru`,
`rules 1 tuning lru`; today's VRAM rule, 2 moves): tuning 29.2 a token for 29.4 (by
session 29.6, 27.1, 38.2, 24.7, 26.3 for 30.3, 25.1, 39.2, 26.8, 25.6), held out 32.7 for
30.8 (27.7, 47.6, 30.3, 21.9, 36.0 for 29.4, 37.7, 29.9, 21.1, 36.1). The real session
gains 6%; the session of one short reply after one prompt loses 26%, the case the keep
study warned of. The 14% it measured were on texts read and then written on as one kind. Main (90820ae,
merged here) has since built that rule with its counts starting with the text, not with
the warm-up (`lab/qkeep.py`'s `Store`): these replays use the lab's `Faded`, which starts
them with the warm-up, so the one-reply case may read better in the engine than here.

## What is not done

- Nothing is built or measured on the rig: every number is a replay's count, and the
  cost of a move and of setting VRAM (150 us an expert) is the engine's figure for a step,
  not a measurement of eight a token or of hundreds at once.
- Never waiting is replayed with exact mode's picks; what moves do to its stand-ins and
  its output is not known.
- Six sessions written by the model in one rig job each, with short replies; one real
  session of length. The tools were answered from files, not run, so no session holds a
  failing test and its repair. `answers` is 59 tokens in all the tuning sessions: that
  count of the rule by kind is untested there.
- The rule by kind's guard against a session of another kind (skip the setting when what
  it set last was little used) is an idea, not replayed. Nor is seeding with less weight.
- The prompts the server runs again whole are not replayed: there a piece is the model's
  own earlier text, which sets VRAM well for the reply (the server removes them since).
- The literature's rules (`docs/prior-art.md`) were read as search summaries, not papers.

## Co-activation: would knowing which experts are picked together put more of a reply in VRAM?

**Status:** research in the lab, 2026-11-26, after other developers suggested
expert co-activation profiling. Replay of the routing recorded for this study and for the
keep study: counts, no clock, no engine change, no model. Not repeated.
One job was stopped for a test by hand: the five tuning sessions were not
replayed row by row with `rules`, and their column below is the mean each `tune` command
printed.

**In short.** Co-activation is there, and it is strongest where VRAM cannot use it. Within a
token, the layer before's picks and the rule's own count name 45% of a layer's ten picks
among its ten likeliest experts where the count names 27%; from one token to the next the
gain is 27 to 35%. Of the picks VRAM lacks at a written token, 10 to 21% are among their
layer's ten likeliest outside VRAM by co-activation and not by the count. But an expert
moved into VRAM serves from the next token on, and what it is worth is how often the next
hundred tokens pick it, which co-activation knows little better than the count does. With
the table's votes added to the count, VRAM serves **57.3% of real1's written
picks for today's 57.0** (the replies' first 600 tokens 54.3 for 53.9, the rest 60.0 for
59.7); over eight recordings never counted in a table +0.3 points, between -0.5 and +0.7;
a table counted on the session itself with hindsight, which no engine can have, +0.4. The
rule that knows the next 128 tokens serves 67.3% with the same 8 moves. **Not worth
building**: 0.15 ms of a token.

```
C=<the repository>/results/cache   PYCPU=<the repository>/.venv/Scripts/python   OPENBLAS_NUM_THREADS=1 (one thread; in rig.sh where a command takes over a minute)
$PYCPU -I lab/qcoact.py                                  # the self-check, no data needed
$PYCPU -I lab/qcoact.py $C same                          # 8 s: this study's fourth row on the sessions held out, to the digit
$PYCPU -I lab/qcoact.py $C pairs tune                    # 45 s; then `pairs` (50 s): what co-activation says of a layer's picks
$PYCPU -I lab/qcoact.py $C misses                        # 55 s: which of VRAM's misses it names; `misses 32` with a table of the next 32 tokens
$PYCPU -I lab/qcoact.py $C tune ahead1|ahead32|ahead128|ahead512|raise32|more|raisemore|self|online|any|reads|slow|future|future16   # the constants, on the tuning sessions; 30 to 170 s each
$PYCPU -I lab/qcoact.py $C rules study,today,raise,ahead real1 real2 held-read qa chat python prose reply     # 70 s; rows own,future,future16,hindsight,ahead16: 75 s; next,online,self,slow,both: 160 s
```

**What was replayed.**

- **This study's replay**, with two hooks added to `lab/qhot.py` that change nothing by
  default: `same` gives 57.04, 39.90, 46.71, 65.34 and 40.97% for the five sessions held
  out under "today's rule, 8 moves a token", the log of record to the digit.
- **The engine's rule as it is now** (main 5b92f35) is that row with two things built since:
  a piece ranks what was written first (the row "written first": `standing`) and a piece of
  fewer than 256 tokens trades nothing (`TRADES`). A step moves 8 experts a token never
  waiting, each in VRAM from the next token on. That is "today" below. VRAM 2,560 experts,
  RAM 8,642 by the keep study's rule, as in the tables above.
- **The recordings**: this study's ten sessions, and the keep study's six texts taken as
  sessions of one prompt (a text's first 1,000 tokens; `reply`: its own 1,354) and one reply.
- **A table** is counted on other recordings than the one replayed: the five tuning
  sessions and the keep study's three tuning texts (wiki, rust, doc), 30,306 tokens; for one
  of those eight, the other seven. Eight recordings are never in a table: real1 and real2
  sessions, held-read, qa, chat, and the texts python, prose and reply. Every constant was
  chosen on the five tuning sessions.
- **What a table holds**: for every expert a of a layer and every expert b of the same
  layer, how much more often b is picked by the next token after a token that picked a than
  b is picked at all, P(b | a) - P(b), a's row shrunk toward P(b) by 5 uses; or the mean of
  that over the next 32 tokens. 48 layers of 512 by 512 numbers. A second table, for the
  measurement only: b of the next layer, by the same token.
- **A token's votes**: the sum of the rows of its ten picks in each layer.

### 1. Co-activation as it is

```
$PYCPU -I lab/qcoact.py $C pairs tune          $PYCPU -I lab/qcoact.py $C pairs
```

The share of a layer's ten picks that are among the layer's first 10 experts by a score,
and among its first 53 (a layer's slots in VRAM); written tokens, layers 1 to 47, up to
2,000 tokens a recording. By chance 2% and 10%. The count is the rule's own: an expert's
uses fading to half in 32 tokens, as it stands before the token. The two weights (16 and
16) were chosen on the tuning sessions.

| first 10; first 53, % | real1 | real2 | held-read | qa | chat | python | prose | reply | mean |
|---|---|---|---|---|---|---|---|---|---|
| how often the expert is picked in other recordings | 5.8; 27.1 | 5.7; 28.6 | 7.0; 26.7 | 5.1; 18.1 | 5.9; 24.6 | 14.6; 45.3 | 1.6; 8.8 | 13.8; 37.6 | 7.4; 27.1 |
| the rule's count | 28.5; 65.5 | 23.0; 58.8 | 22.0; 58.3 | 33.1; 71.5 | 20.0; 56.4 | 31.4; 70.6 | 33.2; 66.5 | 28.1; 64.8 | 27.4; 64.1 |
| the votes of the token before, alone | 27.5; 60.2 | 32.0; 67.5 | 30.5; 67.4 | 21.6; 51.3 | 29.1; 66.6 | 34.6; 71.0 | 23.2; 55.2 | 30.1; 63.2 | 28.6; 62.8 |
| the votes of the layer before, same token, alone | 35.8; 73.4 | 46.5; 84.6 | 44.0; 82.1 | 28.0; 61.7 | 43.6; 82.8 | 45.0; 83.5 | 25.6; 59.3 | 40.4; 76.5 | 38.6; 75.5 |
| the count and the token before | 34.1; 70.6 | 34.4; 73.2 | 33.1; 72.9 | 34.6; 70.8 | 31.0; 71.3 | 38.1; 77.2 | 38.3; 72.6 | 34.8; 71.1 | 34.8; 72.5 |
| the count and the layer before | 42.8; 81.3 | 48.7; 86.8 | 46.5; 85.5 | 40.8; 78.4 | 45.2; 85.1 | 47.6; 86.8 | 42.2; 79.6 | 44.6; 82.0 | 44.8; 83.2 |
| the count and both | 42.7; 81.2 | 48.5; 87.2 | 46.4; 86.0 | 39.5; 77.4 | 45.1; 85.5 | 47.2; 86.8 | 42.5; 80.7 | 44.2; 82.1 | 44.5; 83.4 |

- **Within a token, across layers: yes, and far beyond frequency.** A layer's picks follow
  the layer before's: its votes alone name 39% of the ten in the first 10 where frequency
  names 7%, and with the count 45% for the count's 27% (83% for 64% in the first 53). No
  move can use it: a layer follows the layer before within the same token, and a move
  serves from the next token on. What reads ahead from the SSD within a token already has
  a better predictor, the next layer's own router (`docs/prior-art.md`: right at 90% and
  more one layer ahead in the literature).
- **Across tokens: yes, beyond recency.** The token before's picks add 7 points in the first
  10 and 8 in the first 53 to the count (the Q&A session, whose kind no recording of the
  pool has: 1.5 and -0.7). On real2, the read session, the chat and
  the Python file the votes alone, from a table of other recordings, name more of the next
  token's picks than the session's own count does.
- **A table over all 48 layers of the token before** is no better on balance than the
  same layer's (four layers of real1, in an exploration that is not in the
  script: the first 53 with the count 69.7, 69.8, 75.0, 75.7% for the same layer's 65.4,
  69.9, 74.5, 78.2). The replays use the same layer's.

```
$PYCPU -I lab/qcoact.py $C misses
```

Today's rule replayed, and looked at behind every written token (real1:
every fourth): of the next token's picks that VRAM lacks, the share among their layer's
first 10 experts outside VRAM by a score (a layer has 459 outside on average); a table of
the next token.

| | real1 | real2 | held-read | qa | chat | python | prose | reply |
|---|---|---|---|---|---|---|---|---|
| picks a token that VRAM lacks | 208 | 291 | 248 | 184 | 260 | 168 | 195 | 204 |
| named by the rule's count, % | 19.8 | 18.7 | 18.6 | 22.3 | 18.5 | 20.8 | 21.1 | 20.1 |
| by co-activation's votes | 23.1 | 31.6 | 31.0 | 16.2 | 30.4 | 27.1 | 21.5 | 23.9 |
| **by the votes and not by the count** | **14.1** | **20.5** | **20.7** | **9.9** | **20.4** | **16.2** | **13.5** | **14.3** |
| by count and votes together, the same ten | 23.9 | 24.7 | 24.9 | 24.8 | 23.7 | 25.7 | 25.7 | 24.5 |
| the layer's one first by the count; by count and votes | 3.4; 4.4 | 3.4; 4.9 | 3.1; 4.5 | 3.7; 4.2 | 2.8; 3.9 | 3.7; 4.9 | 3.9; 5.0 | 3.6; 4.6 |

So 10 to 21% of a reply's VRAM misses are predictable from co-activation and not from the
rule's counts, when ten experts a layer may be named; the count names 19 to 22%. Named
one a layer, which is nearer to what 8 moves a token can act on, the count with the votes
names 4 to 5% of the misses where the count names 3 to 4%.

### 2. Rules an engine could run with it

The engine's limits throughout: the same VRAM, 8 moves a written token, a move in VRAM
from the next token on, nothing known of the future, a move only of an expert RAM holds.

- **The partners' worth raised**: behind every token, read or written, each pick adds its
  row of the table to the votes; a step trades by count + 3 * votes among the token's own
  picks, as today. The votes are the last token's (fading to half in a token); votes that
  fade as the count does gain the same.
- **Partners moved in ahead**: the same score, and a step may move any expert RAM holds,
  picked by this token or not.
- **Variants**: a table of the next token alone; 16 partners an expert kept and the rest
  dropped; no table from elsewhere, the session's own tokens counted as they pass.
- **For comparison**: a table counted on the session itself, all of it, with hindsight; no
  table but a second count of the expert's own (its written uses fading to half in 400
  tokens, a tenth of its weight beside the first); the rule that knows the future (a step
  trades by how often the next 128 written tokens pick each expert, any expert of the
  model); this study's bound (a hot set chosen with hindsight for each reply, no limit on
  moves).

VRAM's share of the written picks, %. The generated sessions' column is the mean of the
five tuning sessions, on which the constants were chosen, each with the table of the
others (`tune`).

| rule | real1 | real2 | generated, tuning | held-read | qa | chat | python | prose | reply | mean of the eight never counted |
|---|---|---|---|---|---|---|---|---|---|---|
| this study's "today's rule, 8 moves" | 57.0 | 39.9 | 51.1 | 46.7 | 65.3 | 41.0 | 65.5 | 60.0 | 57.9 | 54.2 |
| **the engine today** | **57.0** | **39.9** | **52.6** | **48.9** | **62.1** | **46.4** | **65.5** | **60.0** | **57.9** | **54.7** |
| **co-activation: the partners' worth raised** | **57.3** | **40.4** | **53.4** | **49.3** | **61.6** | **47.0** | **66.2** | **60.1** | **58.5** | **55.1** |
| co-activation: partners moved in ahead | 57.1 | 40.2 | 53.2 | 49.0 | 61.5 | 46.5 | 66.1 | 59.7 | 58.4 | 54.8 |
| the same, 16 partners an expert | 57.1 | 40.7 | | 49.0 | 61.7 | 46.3 | 65.9 | 59.4 | 58.1 | 54.8 |
| moved in ahead by a table of the next token alone | 57.1 | 40.0 | 52.9 | 49.1 | 62.1 | 46.4 | 65.9 | 60.0 | 58.2 | 54.9 |
| the same, counted in the session as it passes | 57.1 | 39.4 | 52.7 | 48.9 | 61.7 | 46.1 | 65.5 | 59.8 | 57.7 | 54.5 |
| a table of the session itself, with hindsight | 56.9 | 41.3 | 54.6 | 50.4 | 61.2 | 47.4 | 64.7 | 60.3 | 58.4 | 55.1 |
| no table: a second, slower count of the expert's own | 57.3 | 39.9 | 53.0 | 48.9 | 62.1 | 46.7 | 66.0 | 61.4 | 58.7 | 55.1 |
| the partners' worth raised and the second count | 57.8 | 40.3 | 53.7 | 49.4 | 62.1 | 47.3 | 66.6 | 61.6 | 59.1 | 55.5 |
| knows the next 128 tokens, moves only the token's own picks | 67.0 | 45.5 | | 59.1 | 69.5 | 55.1 | 73.4 | 70.3 | 68.3 | 63.5 |
| **knows the next 128 tokens, any expert, 8 moves** | **67.3** | **45.4** | **63.0** | **59.3** | **70.6** | **55.6** | **72.8** | **70.5** | **67.9** | **63.7** |
| the same, 16 moves | 66.7 | 54.8 | 64.2 | 61.3 | 72.1 | 61.6 | 71.3 | 68.3 | 65.1 | 65.2 |
| a hot set chosen with hindsight for each reply | 54.9 | 64.3 | 58.9 | 54.6 | 67.6 | 64.0 | 62.6 | 58.5 | 56.8 | 60.4 |

A reply's first 600 tokens apart from the rest, where a recording has both (real1:
5,961 written tokens in its eleven replies' starts, 6,732 after; the texts:
600 and 3,400, `reply` 600 and 600):

| first 600 tokens of a reply; the rest, % | real1 | held-read | qa | python | prose | reply |
|---|---|---|---|---|---|---|
| the engine today | 53.9; 59.7 | 50.0; 45.3 | 62.4; 54.2 | 59.1; 66.6 | 60.8; 59.9 | 60.6; 55.1 |
| the partners' worth raised | 54.3; 60.0 | 50.2; 46.3 | 62.0; 53.5 | 59.7; 67.3 | 60.9; 59.9 | 61.4; 55.5 |
| partners moved in ahead | 54.1; 59.8 | 49.8; 46.3 | 61.8; 53.3 | 59.8; 67.3 | 60.5; 59.6 | 61.4; 55.4 |
| the partners' worth raised and the second count | 54.9; 60.4 | 50.1; 47.1 | 62.4; 54.1 | 59.3; 67.9 | 61.0; 61.7 | 62.0; 56.2 |
| knows the next 128 tokens, 8 moves | 65.2; 69.2 | 58.8; 60.6 | 70.7; 68.9 | 68.8; 73.6 | 69.9; 70.6 | 69.2; 66.6 |
| a hot set chosen with hindsight for each reply | 54.2; 55.5 | 57.5; 45.2 | 68.2; 54.1 | 49.3; 65.0 | 57.4; 58.7 | 59.2; 54.5 |

- **Co-activation gains 0.3 points** over the eight recordings never counted (the partners'
  worth raised: +0.3 on real1, +0.5 on real2, +0.4 to +0.7 on
  the read session, the chat and the code, +0.1 on prose, -0.5 on the Q&A session), and 0.8
  on the tuning sessions its constants were chosen on. A reply's start gains what the rest
  gains (real1 +0.4 and +0.3).
- **Moving partners in before they are picked gains less than raising them** (+0.1): an
  expert named by its partners and not yet picked is a worse move than one this token
  picked. The count alone with any expert RAM holds: 52.3 for 52.6 (`tune any`).
- **A table of the session itself does no better** (+0.4; 54.6 for 52.6 on the tuning
  sessions, where its weight was chosen): it is not that the table comes from other text.
  Counted as the session passes it gains nothing (-0.2).
- **Sixteen partners an expert are the whole table** (54.8 for 54.8).
- **A second count of the expert's own gains as much without a table** (+0.4), and the two
  add (+0.8; real1 57.8).
- **The rule that knows the future gains 9.0** (real1 10.3), also when it may
  move only what the token picked (8.8): which experts may come is not what is missing.
  With 16 moves it gains no more on long replies (66.7 for 67.3); short replies after long
  reads gain (real2 54.8 for 45.4, the chat 61.6 for 55.6), and there
  the hot set chosen once for the reply is still ahead (64.3, 64.0).

### 3. Why: a move is worth what the next hundred tokens pick, and that is not the next token

```
$PYCPU -I lab/qcoact.py $C tune future          $PYCPU -I lab/qcoact.py $C misses
```

The rule that knows the future, by how far it looks (the five tuning sessions, 8 moves;
today's rule 52.6):

| the next ... written tokens | 8 | 32 | 64 | 128 | 256 | 512 | 2,048 |
|---|---|---|---|---|---|---|---|
| VRAM's share of the written picks, % | 48.9 | 57.4 | 62.0 | 63.0 | 59.1 | 55.4 | 53.5 |

Knowing the next 8 tokens exactly and moving by them serves less than today's rule: what
leaves VRAM is then whatever those 8 tokens happen not to pick. What a move is worth is
decided over 64 to 128 tokens. Behind every written token, how often the next 32 written
tokens pick the expert a move would bring, each layer's first outside VRAM by a choice:

| picks by the next 32 written tokens | real1 | real2 | held-read | qa | chat | python | prose | reply |
|---|---|---|---|---|---|---|---|---|
| today's move: the token's own pick with the highest count | 2.89 | 3.81 | 2.97 | 3.07 | 3.07 | 2.37 | 2.76 | 2.81 |
| any expert, by the votes alone (a table of the next token) | 2.05 | 3.81 | 2.90 | 1.51 | 2.75 | 2.28 | 1.29 | 2.28 |
| any expert, by count and votes | 3.13 | 3.90 | 3.05 | 3.38 | 2.96 | 2.87 | 2.82 | 3.05 |
| by count and votes, a table of the next 32 tokens (`misses 32`) | 3.01 | 4.21 | 3.26 | 3.14 | 3.05 | 2.84 | 2.40 | 3.02 |
| the one the future names | 8.90 | 10.07 | 8.91 | 8.39 | 8.84 | 8.10 | 9.47 | 9.14 |
| the one that leaves (VRAM's lowest count) | 0.91 | 0.15 | 0.99 | 0.65 | 0.77 | 1.04 | 0.99 | 1.04 |

Co-activation names the next token's picks about as well as the count, and the experts it
names are picked 2 times in the next 32 tokens where the count's are picked 3 and the
future's 9. Added to the count it raises a move's worth by 8% on real1
(between -4 and +21% over the eight); the future triples it.

### 4. What it would cost, and the verdict

- **Bytes**: 16 partners an expert and a weight each, 24,576 experts: 1.2 MB of table
  (the whole table is 12.6 million numbers, 50 MB as it is replayed), a file made per model
  from some 30,000 recorded tokens of the kind of work it is to serve, and 98 KB of votes.
- **Work a token**: 480 picks times 16 additions, and for partners moved in ahead a pass
  over the 24,576 scores where today's step looks at its own 200 picks outside VRAM: tens of
  microseconds beside a token's 30 ms. Estimated, not measured.
- **Gain**: 0.3 points of VRAM's share on real1, 0.15 ms of a written token at
  0.5 ms a point (`results/qwen-kernels.md`), half a percent of its time: less than two
  runs of the same thing differ by. With the second count 0.8 points, 0.4 ms.
- **Verdict: do not build it.** The suggestion is sound as a measurement (experts are
  picked together, across layers and across tokens, far beyond their frequency) and does
  not pay as a placement rule under this engine's limits, because the knowledge it adds
  is of the next token and a move needs the next hundred. The one result that would
  change this is a source of knowledge of what a reply picks 64 to 128 tokens on: worth 10
  points, 5 ms of a token.

### 5. Seen on the way

- **A second, slower count in a step's score** (`tiers::Worth` keeps one fading in 400
  tokens for RAM already, of every token's uses; this one is of written tokens): +0.4
  points without a table, +0.3 on real1. One number an expert more and a
  sum. Small; not worth a rig job of its own.
- **Do not move experts on the evidence of the next few tokens.** A step that knew its next
  8 tokens exactly would serve less from VRAM than today's (48.9 for 52.6). Whatever names
  only the next tokens' picks, the draft head's included, is the wrong evidence for a move.
- **More moves are no longer the lever once the right experts are known**: 16 moves for 8
  add nothing to the rule that knows the future on long replies. With today's knowledge
  they did (above: 54.5 for 51.1 on the tuning sessions).
- **Short replies after long reads are bound by where VRAM starts, not by knowledge**: on
  real2 and the chat a hot set fixed at the reply's start with
  hindsight serves 64% where knowing the future at 8 moves serves 45 and 56%. That is the
  rule by kind's setting VRAM at once (above), not a matter of co-activation.

### Not tested

- Nothing on the rig: every number is a replay's count; the table's work a token is an
  estimate.
- A table across layers was looked at for the next token on four layers only, and not
  replayed; nor one of more than pairs (groups of experts, the main directions of co-use:
  the keep study tried those for RAM and found 0.1 to 0.2 reads a token).
- Partners that RAM lacks, read from the SSD to be moved in: moving partners RAM holds
  gains less than raising a token's own picks, so it was not tried.
- A table made of earlier real sessions: there is one long real
  session, and the table counted on that session itself with hindsight gains nothing on
  it (56.9 for 57.0).
- Two of the real sessions, six written by the model with short replies, one long
  session in all. Never waiting is replayed with exact mode's picks.
- The literature (`docs/prior-art.md`) was read as abstracts and pages through a
  summarizing tool.

## What a reply finds in memory when it starts, and what could be put there

**Status:** research in the lab, 2026-11-26, on a question a real session raised (S6 in
`results/client.md`). Replay of the routing recorded for this study: counts, no clock, no
engine change, no model. Not repeated. Where a time is given it is a count
times a constant (0.5 ms of a written token a point of VRAM's share:
`results/qwen-kernels.md`; 0.15 ms an expert moved into VRAM: above), never measured.

**In short.** In the real sessions recorded a reply's first 50 tokens find 33% of their
picks in VRAM and 10% are stood in for; from its 200th token on it is 59% and 5 to 6%. A
reply of 150 to 400 tokens is all start. What is known when a reply starts is that it
begins with thinking, and what thinking, answers and calls used earlier in the
conversation. A count of each kind's uses, and VRAM set by it where the reply begins, puts
47% of the first 50 tokens' picks in VRAM (40% if at most 512 experts are set), 50% of the
first 200 for 45, 51% of a reply of fewer than 400 tokens for 47, and 57.4% of all written
picks for 56.8: 430 to 1,150 experts moved a reply. RAM read ahead by the same counts
lowers what is stood in for over the first 50 tokens from 9.7 to 7.4% if it is all in
memory before the first token and to 8.9% at the pace the drive can give it, for 1,100
reads a reply. The rule that knows the reply's next 128 tokens and has the same moment to
act in puts 61% and 68% of the first 50 and 200 tokens' picks in VRAM and stands in for
5%. So what can be known closes half of the gap over the first 50 tokens, a fifth over the
first 200 and a sixth over a short reply; the rest is knowledge of the reply itself.
**Worth one small build and a rig test (the set where a reply begins, capped), not a
lever:** a short reply gains 3 to 4 points, some 2 ms of its 45 to 50 ms a token.

```
C=<the repository>/results/cache   PYCPU=<the repository>/.venv/Scripts/python   OPENBLAS_NUM_THREADS=1 (one thread; every command under a minute, outside rig.sh)
$PYCPU -I lab/qstart.py                                              # the self-check, no data needed
$PYCPU -I lab/qstart.py $C same                                      # 8 s: the co-activation study's row "the engine today", to the digit
$PYCPU -I lab/qstart.py $C log $C/client/session-4.log $C/client/session-5.log $C/client/session-6.log    # the server's own counts
$PYCPU -I lab/qstart.py $C start                                     # 15 s: section 1
$PYCPU -I lab/qstart.py $C know                                      # 15 s: section 2
$PYCPU -I lab/qstart.py $C tune think|k|first|all|kind|again|most|half|ram|swap    # 20 to 30 s each: the constants, on the tuning sessions
$PYCPU -I lab/qstart.py $C rules ROW,ROW,ROW [before|short] [vram=N] [NAME ...]    # 40 s for three rows on the ten sessions: section 3
#   the rows: today,start,early  256,512,think  first,seeded,again  lend,kind,fetch  swap,lately,paced  ram-early,both,both-early  future,ahead  half250,half4000
```

The logs are `results/cache/qwen-start/q_*.log` (not shipped).

**What was replayed.** The co-activation study's replay of "the engine today" (a piece
ranks what was written first, a piece of fewer than 256 tokens trades nothing, a step moves
8 experts a token never waiting; qwen4.rs's trading has not changed since), with one hook
added to `lab/qhot.py` that changes nothing by default: a rule's `begin`, called where a
reply begins. `same` gives 57.0, 39.9, 48.9, 62.1 and 46.4% for the five sessions held out:
that study's row. VRAM 2,560 experts, RAM 8,642 by the keep study's rule. A group's tokens
are taken together: the two real sessions (12 replies, 12,800 written tokens; real1 is
11 of the replies), held-read, qa and chat (20 replies, 5,090), the five tuning sessions (28
replies, 6,268). **Stood in for** is the share of picks whose expert neither VRAM nor RAM
holds when the token picks it; the replay holds it from the next token on, as never waiting
reads it in behind the token. The picks are exact mode's.

### 1. The start as it is

The engine's own lines first: three real sessions of Claude Code (the server's
log, counts only; 97 replies, 165,689 tokens, never waiting):

| replies of | replies | tokens | tok/s | VRAM's share of their picks, % | stood in for, % |
|---|---|---|---|---|---|
| under 100 tokens | 3 | 268 | 25.4 | 40.3 | 9.7 |
| 100 to 199 | 13 | 1,863 | 25.1 | 42.1 | 10.6 |
| 200 to 599 | 33 | 10,811 | 27.9 | 48.5 | 8.0 |
| 600 to 1,999 | 20 | 25,270 | 32.1 | 56.9 | 5.9 |
| 2,000 or more | 28 | 127,477 | 33.2 | 57.8 | 4.9 |
| under 600, at a conversation's start | 3 | 434 | 27.5 | 43.2 | 8.4 |
| under 600, after a read of under 256 tokens | 33 | 8,566 | 27.2 | 47.6 | 8.4 |
| under 600, after a read of 256 tokens or more | 13 | 3,942 | 27.9 | 47.6 | 8.5 |

A reply's length says it; what it follows does not (47.6% and 8.4% after a tail, 47.6% and
8.5% after a long read). The sixth session alone, which held 2,096 experts in VRAM at a
context of 65,536: 37 to 40% and 12 to 13.5% for replies of under 200 tokens.

The replay, by what came before the reply (`start`). VRAM's share of the picks; RAM's;
stood in for, %:

| a reply's first ... tokens | the two real sessions | held-read, qa, chat | the five tuning sessions |
|---|---|---|---|
| **every reply** (12, 20, 28 replies): 50 | 32.8; 57.4; 9.7 | 42.5; 49.1; 8.4 | 48.4; 44.7; 6.9 |
| 200 | 45.0; 47.9; 7.1 | 49.8; 43.4; 6.8 | 51.4; 42.1; 6.5 |
| 600 | 53.6; 40.6; 5.8 | 56.4; 38.0; 5.5 | 52.8; 41.2; 6.0 |
| the whole reply | 56.8; 37.5; 5.7 | 55.8; 38.6; 5.6 | 52.8; 41.3; 5.9 |
| **after a read of under 256 tokens** (10, 11, 20): 50 | 33.3; 56.8; 9.9 | 42.3; 50.4; 7.2 | 52.2; 42.0; 5.8 |
| 200 | 45.3; 47.7; 7.1 | 53.0; 41.5; 5.5 | 54.1; 40.4; 5.5 |
| 600 | 54.3; 40.0; 5.8 | 60.8; 34.8; 4.4 | 54.9; 39.8; 5.3 |
| **after a read of 256 tokens or more** (0, 6, 3): 50 | | 48.1; 41.6; 10.3 | 45.6; 44.4; 10.0 |
| 200 | | 48.0; 43.8; 8.3 | 49.1; 43.4; 7.4 |
| 600 | | 49.9; 43.3; 6.8 | 51.9; 41.9; 6.1 |
| **at the conversation's start** (2, 3, 5): 50 | 30.5; 60.4; 9.1 | 31.8; 59.3; 8.9 | 35.1; 55.4; 9.5 |
| 200 | 42.9; 49.7; 7.3 | 40.2; 50.5; 9.2 | 42.0; 48.4; 9.7 |
| 600 | 48.7; 45.6; 5.7 | 49.4; 42.7; 7.9 | 42.0; 48.4; 9.7 |

By the kind of the tokens (VRAM's share; stood in for, %):

| | real1 and real2 | held-read, qa, chat | the five tuning |
|---|---|---|---|
| thinking, in a reply's first 50 tokens | 30.5; 10.0 | 41.7; 7.8 | 44.9; 6.9 |
| calls, in a reply's first 50 tokens | 43.9; 9.8 | 41.7; 10.4 | 60.6; 7.4 |
| thinking, in the whole reply | 49.9; 5.0 | 58.1; 5.1 | 52.3; 4.6 |
| answers, in the whole reply | 61.7; 4.5 | 51.6; 5.8 | 49.9; 3.9 |
| calls, in the whole reply | 55.4; 6.7 | 42.8; 10.1 | 53.4; 7.4 |

- **The real sessions**: 33% of the first 50 tokens' picks from VRAM, 49% of tokens 51 to
  200, 59 to 60% from token 201 on (by difference of the rows); stood in for 9.7%, 6.2%, 5.0
  to 5.6%. The replay and the log agree on the shape: 45.0% and 7.1% over a reply's first
  200 tokens beside the log's 42.1% and 10.6% for replies of 100 to 199 tokens and 48.5%
  and 8.0% for those of 200 to 599. The log stands in for more: its picks are never
  waiting's, and an expert asked for is not there one token later.
- **It is the start as such, whatever came before**: 33 to 52% of the first 50 tokens' picks
  after a tail, 46 to 48% after a long read, 31 to 35% at a conversation's start. After a
  long read RAM is what suffers: 10.0 to 10.3% stood in for over the first 50 tokens.
- **It is the thinking**: a reply begins with it (438 of the real sessions' 600 first-50 tokens),
  and where a reply begins VRAM holds what the call before used: 30.5% of the thinking's
  picks in a reply's first 50 tokens for 43.9% of a call's.

### 2. What is known where a reply begins, and what each thing would serve

```
$PYCPU -I lab/qstart.py $C know
```

For VRAM: of the picks of a reply's first 50, 200 and 600 tokens, the share a hot set
would serve that was chosen where the reply begins on one thing known then and held still
(a layer's slots as they are; of equals what VRAM holds stays). Replies after a read of
under 256 tokens:

| the hot set chosen on | real1 and real2 | held-read, qa, chat | the five tuning |
|---|---|---|---|
| the reply's own first tokens (hindsight) | 74.2, 61.9, 58.9 | 73.2, 71.2, 68.7 | 74.9, 65.4, 62.8 |
| what VRAM holds (today, before any move) | 24.2, 29.8, 34.1 | 33.8, 31.7, 32.3 | 48.1, 48.2, 42.9 |
| the reply before, its last 200 tokens | 23.8, 29.1, 33.3 | 34.5, 32.3, 32.1 | 52.5, 51.1, 45.6 |
| all written before | 19.8, 30.6, 37.8 | 40.9, 38.1, 38.0 | 50.8, 50.6, 45.9 |
| all the thinking before | 45.0, 33.8, 27.4 | 40.6, 39.0, 39.0 | 55.2, 48.5, 43.1 |
| earlier replies' first 50 tokens | 45.6, 33.0, 25.8 | 48.2, 40.3, 34.4 | 55.5, 51.7, 46.2 |
| earlier replies' first 200 tokens | 39.9, 35.9, 35.3 | 43.2, 39.1, 37.1 | 53.4, 52.4, 47.1 |
| all written before, a set for each kind, each token by its kind's | 44.5, 43.5, 43.6 | 49.1, 42.1, 40.1 | 61.7, 58.6, 53.3 |
| the read before it (the tool's result) | 36.5, 26.9, 23.7 | 47.2, 48.4, 44.3 | 41.0, 39.3, 34.9 |
| other sessions' replies' first 200 tokens | 23.3, 31.2, 36.1 | 39.7, 46.3, 48.8 | 43.1, 43.6, 43.5 |

- **The kind is the best thing known**: a set for each kind serves 44 to 62% of the first 50
  tokens' picks and 42 to 59% of the first 200, where what VRAM holds serves 24 to 48%. On
  the real sessions what VRAM holds is the reply before's end, and serves as that does
  (24.2 and 23.8% of the first 50 tokens' picks).
- **The first tokens of earlier replies** serve the first 50 as the thinking does (45.6 for
  45.0) and then fall behind the kinds' sets (33.0 for 43.5 over 200): a reply's first 200
  tokens are thinking and then a call, in other proportions each time.
- **The tool's result** names 36 to 47% of the first 50 tokens' picks. A step's `Recent`
  already counts it.
- **After a long read** VRAM holds what was written most (`standing`), 43.8, 39.5, 33.0 on
  held-read, qa and chat; the kinds' sets 53.6, 47.4, 40.2.
- **A session's first reply** has nothing of its conversation: what VRAM holds serves 21.0,
  16.8, 15.9 (the real ones), other sessions' replies' first 200 tokens 51.2, 55.2, 49.0
  (held-read, qa, chat: 20.6, 19.0, 16.4 and 37.3, 38.1, 37.6).
- **No set held still reaches what the moves reach later**: the bound is 59 to 69% over 600
  tokens, the kinds' sets 40 to 53%, today's moves 54 to 61% (section 1). A set is for the
  first 50 to 200 tokens.

For RAM: the experts a reply's first tokens pick that memory lacks where it begins. Each
is stood in for once and then read, so the share stood in for at a start is a count of
experts.

| | real1 and real2, after a tail | held-read, qa, chat, after a tail | after a long read | the five tuning, after a tail | after a long read |
|---|---|---|---|---|---|
| experts the first 50 tokens pick that memory lacks | 1,938 | 1,415 | 1,905 | 1,207 | 1,917 |
| the first 200 tokens | 4,324 | 2,429 | 2,952 | 2,370 | 3,887 |
| as a share of the first 50 tokens' picks, % | 8.1 | 6.0 | 8.2 | 5.0 | 8.0 |
| of them, in memory when the reply before ended, % | 20.8 | 21.7 | 60.2 | 15.9 | 57.0 |
| used by written tokens before, % | 99.6 | 73.7 | 84.1 | 74.8 | 61.4 |
| among the 1,024 outside memory that the thinking before names first, % | 32.3 | 19.8 | 33.8 | 34.4 | 32.7 |
| of those 1,024: picked by the first 50 tokens; by the first 200, % | 61.2; 80.1 | 29.6; 44.8 | 67.4; 75.4 | 42.9; 58.7 | 61.1; 83.5 |

- They are known experts: on the real sessions written tokens had used 99.6% of them
  before, and RAM let them go while the reply before wrote its call. After a long read more
  than half were in memory when the reply before ended: the read pushed them out.
- The thinking's count names them well: of the 1,024 experts outside memory it names first,
  61% are picked within the reply's first 50 tokens on the real sessions and 80% within
  200. They are a third of what the first 50 tokens lack.

**How many moves fit in the read.** In a real session (S6) a tail of 21 to 100 tokens
is read in 0.6 to 3.0 s (41 to 44 tokens: 1.0 to 1.9 s) and a long read at 98 to 111 tok/s.
A move is 2.76 MB packed from RAM into memory the GPU copies from, 0.13 ms of the CPU as a
step makes it (0.15 ms in this document's times), and a step fits 8 behind its output. A
tail's 1.0 to 1.9 s are the time of 7,000 to 13,000 such moves on one thread; the sets
below want 400 to 1,250, which is 0.06 to 0.19 s if they are made one after another
before the first token. At a step's 8 a
token a tail of 44 tokens would fit 352: the rows "at most 256" and "at most 512". Every
move also leaves one expert to be read back from the SSD, 2.76 MB, not waited for.

### 3. Rules an engine could run

The limits: the same VRAM and RAM, 8 moves a written token, a move in VRAM from the next
token on, nothing of the future; where a reply begins, as many moves as the rule asks for
(their number is in the tables). `Start` in `lab/qstart.py`:

- **Counted**, for every expert, three numbers: its uses by written tokens of each kind
  (thinking, answers, calls), a use 1, fading to half in 1,000 tokens of the kind. As uses
  a token: the count over what one use a token would add up to.
- **Score** while kind k is written: `recent + 2 * 46.7 * (uses a token of kind k)`.
  `Recent` (tiers.rs) and the kind's count are two estimates of how often the expert is
  picked; 46.7 is what a use a token adds up to in `Recent`, and the kind's is weighed
  twice.
- **Where a reply begins** (its request is read; it will think): in every layer the experts
  outside VRAM that RAM holds, in order of score, trade with those inside in reverse order
  while the lead is more than 2 (`tiers::bulk` on the score); with a cap, the largest leads
  of all layers. The leavers are read back, not waited for.
- **A step** trades 8 by the same score in place of `Recent` alone. A piece trades as
  today.
- **RAM, where a reply begins**: the experts outside memory, in order of the thinking's
  uses a token, take the places of RAM's experts that the three counts and `Recent`
  together name least, while they lead those. Read, not waited for. The replay has no
  clock, so they are all there for the first token; "16 arriving before each token" is the
  same with the drive's pace (it reads some 60 experts in a token's time, and a reply's
  first tokens ask it for 34 to 47 of their own).
- **For comparison**: the rule that knows the future as the co-activation study replayed
  it (a step trades by what the next 128 written tokens pick), and the same with the
  moment the rules above have: where a reply begins VRAM is set at once by what the next
  128 written tokens pick, and every expert they pick that memory lacks is read into RAM.

**The constants**, on the five tuning sessions (`tune`; chosen by VRAM's share of a reply's
first 200 tokens). VRAM's share of a reply's first 50 tokens, of its first 200, of all
written, %; experts set at once a reply; the count's weight 2 where a row names none:

| | first 50; first 200; all | set a reply |
|---|---|---|
| the engine today | 48.4; 51.4; 52.8 | 0 |
| today's count, set at once where a reply begins (weight 0) | 47.2; 50.4; 52.2 | 423 |
| by all written before, through a reply's first 50 tokens | 49.7; 52.3; 53.3 | 270 |
| by the thinking before, through a reply's first 200 tokens: weight 1; 2; 4 | 52.9; 52.4; 53.3 / 53.4; 51.7; 52.7 / 53.2; 50.5; 51.9 | 333; 325; 318 |
| by the thinking before, through a reply's first 25 tokens | 53.5; 53.2; 53.8 | 504 |
| by earlier replies' first 50 tokens, through a reply's first 50 (weight 4) | 53.1; 53.5; 54.0 | 429 |
| by earlier replies' first 200 tokens, through a reply's first 200 | 50.8; 53.0; 53.8 | 244 |
| by the thinking before, while it thinks | 53.7; 53.3; 54.1 | 491 |
| **by the count of the kind being written: weight 1; 2; 4** | 53.0; 53.7; 54.4 / **53.8; 53.7; 54.3** / 53.9; 53.4; 53.9 | 464; 528; 583 |
| the same, VRAM set also where the kind changes: weight 1; 2; 4 | 54.0; 55.4; 55.9 / 56.1; 56.8; 56.9 / 57.0; 57.3; 57.0 | 978; 1,531; 2,022 |
| that with weight 2, at most 64; 128; 256; 512 experts set at once | first 200: 52.4; 53.0; 54.0; 55.4 | 107; 215; 427; 824 |
| that, experts that RAM lacks set too (read first, waited for) | 56.7; 57.3; 57.2 | 1,703, of them 291 read |
| that, the counts fading to half in 250; 500; 2,000; 4,000 tokens | first 200: 56.9; 56.8; 56.8; 56.8 | 1,553 to 1,524 |

Weight 2 is the middle of 1, 2, 4 and one constant for both forms; the half-life cannot
be told apart on sessions that write 600 to 1,600 tokens. For RAM, the share stood in for
over a reply's first 50 tokens, its first 200, all written (today 6.9; 6.5; 5.9):

| | first 50; first 200; all | read ahead a reply |
|---|---|---|
| 256; 1,024; 2,048; 4,096 read ahead by the thinking's count, RAM making room by its own rule | first 50: 6.6; 6.3; 6.4; 6.7 | 210; 798; 1,369; 1,738 |
| for RAM's experts that the three counts name least | 5.5; 5.7; 5.5 | 940 (it stops where the lead ends) |
| the same, and what was used lately stays | 5.7; 5.8; 5.6 | 652 |
| up to 1,024; 4,096 read back that memory held when the reply before ended | first 50: 6.9; 7.0 | 607; 957 |

**The rules on every group** (`rules`). VRAM's share of the picks; the share stood in for,
%, of a reply's first 50, 200 and 600 tokens and of all written tokens; then, a reply,
experts set into VRAM at once and experts read ahead into RAM.

The two real sessions:

| rule | first 50 | first 200 | first 600 | all written | set; read ahead |
|---|---|---|---|---|---|
| **the engine today** | **32.8; 9.7** | **45.0; 7.1** | **53.6; 5.8** | **56.8; 5.7** | 0; 0 |
| **VRAM set where a reply begins, by a count of each kind's uses** | **47.1; 10.0** | **49.8; 7.3** | **55.1; 5.8** | **57.4; 5.7** | 1,146; 0 |
| the same, at most 512 experts set | 40.1; 10.0 | 49.2; 7.2 | 55.0; 5.8 | 57.3; 5.7 | 427; 0 |
| the same, at most 256 | 36.6; 10.0 | 47.9; 7.2 | 54.5; 5.8 | 57.1; 5.7 | 213; 0 |
| set when the reply before ends, before the request is read | 44.0; 9.7 | 49.4; 7.2 | 54.9; 5.8 | 57.3; 5.7 | 902; 0 |
| by one count, of the thinking | 47.5; 10.0 | 48.8; 7.2 | 54.5; 5.8 | 57.2; 5.7 | 1,104; 0 |
| by earlier replies' first 50 tokens | 46.9; 9.9 | 47.9; 7.2 | 54.2; 5.8 | 57.1; 5.7 | 1,348; 0 |
| the counts seeded from what other sessions wrote | 52.0; 9.9 | 52.4; 7.3 | 56.0; 5.8 | 57.6; 5.7 | 1,358; 0 |
| set where a reply begins and where the kind changes | 48.2; 10.0 | 51.7; 7.3 | 56.0; 5.8 | 57.8; 5.7 | 2,046; 0 |
| by kind as this document's first study replayed it (a piece by its own picks) | 43.2; 9.2 | 50.0; 6.9 | 54.7; 5.7 | 56.6; 5.7 | 2,411, of them 888 read; 0 |
| VRAM as today; RAM: 1,024 read ahead by the thinking's count | 32.8; 8.6 | 45.0; 6.8 | 53.6; 5.6 | 56.8; 5.6 | 0; 853 |
| RAM: read ahead for the experts the counts name least | 32.8; 7.3 | 45.0; 6.3 | 53.6; 5.5 | 56.8; 5.6 | 0; 1,568 |
| **RAM: the same, what was used lately stays** | **32.8; 7.4** | **45.0; 6.4** | **53.6; 5.5** | **56.8; 5.6** | 0; 1,074 |
| RAM: the same, 16 arriving before each token | 32.8; 8.9 | 45.0; 6.8 | 53.6; 5.7 | 56.8; 5.7 | 0; 1,074 |
| RAM: the same, read ahead when the reply before ends | 32.8; 9.0 | 45.0; 6.9 | 53.6; 5.7 | 56.8; 5.7 | 0; 1,115 |
| **VRAM set and RAM read ahead where a reply begins** | **47.1; 7.2** | **49.8; 6.4** | **55.1; 5.5** | **57.4; 5.6** | 1,146; 1,133 |
| both when the reply before ends | 44.0; 8.7 | 49.4; 6.9 | 54.9; 5.7 | 57.3; 5.7 | 902; 1,193 |
| knows the next 128 tokens, 8 moves a token | 45.9; 9.0 | 58.3; 6.4 | 64.9; 5.4 | 67.1; 5.4 | 0; 0 |
| **knows the next 128 tokens and has the read's moment** | **60.6; 4.8** | **67.5; 5.0** | **68.4; 4.8** | **68.8; 5.1** | 1,230, of them 396 read; 2,953 |

held-read, qa and chat:

| rule | first 50 | first 200 | first 600 | all written | set; read ahead |
|---|---|---|---|---|---|
| **the engine today** | **42.5; 8.4** | **49.8; 6.8** | **56.4; 5.5** | **55.8; 5.6** | 0; 0 |
| **VRAM set where a reply begins, by a count of each kind's uses** | **49.0; 8.6** | **52.9; 6.9** | **57.5; 5.6** | **56.8; 5.7** | 633; 0 |
| the same, at most 512 experts set | 48.1; 8.5 | 52.6; 6.9 | 57.3; 5.6 | 56.6; 5.7 | 432; 0 |
| the same, at most 256 | 46.2; 8.4 | 51.7; 6.8 | 56.9; 5.5 | 56.2; 5.6 | 218; 0 |
| set when the reply before ends, before the request is read | 46.7; 8.0 | 51.4; 6.7 | 56.7; 5.5 | 56.1; 5.6 | 391; 0 |
| by one count, of the thinking | 48.8; 8.6 | 52.5; 7.0 | 57.3; 5.6 | 56.6; 5.7 | 618; 0 |
| by earlier replies' first 50 tokens | 49.9; 8.7 | 53.2; 7.0 | 58.2; 5.6 | 57.4; 5.7 | 688; 0 |
| the counts seeded from what other sessions wrote | 51.7; 8.7 | 53.6; 7.0 | 56.8; 5.6 | 56.2; 5.7 | 874; 0 |
| set where a reply begins and where the kind changes | 53.3; 8.6 | 55.5; 6.9 | 58.9; 5.6 | 58.1; 5.7 | 1,470; 0 |
| by kind as this document's first study replayed it | 44.7; 8.0 | 50.1; 6.6 | 55.7; 5.4 | 55.1; 5.5 | 874, of them 197 read; 0 |
| VRAM as today; RAM: 1,024 read ahead by the thinking's count | 42.5; 7.9 | 49.8; 6.6 | 56.4; 5.4 | 55.8; 5.5 | 0; 804 |
| RAM: read ahead for the experts the counts name least | 42.5; 6.8 | 49.8; 5.9 | 56.4; 5.1 | 55.8; 5.2 | 0; 1,477 |
| **RAM: the same, what was used lately stays** | **42.5; 6.9** | **49.8; 6.1** | **56.4; 5.2** | **55.8; 5.3** | 0; 865 |
| RAM: the same, 16 arriving before each token | 42.5; 7.7 | 49.8; 6.4 | 56.4; 5.3 | 55.8; 5.4 | 0; 864 |
| RAM: the same, read ahead when the reply before ends | 42.5; 8.0 | 49.8; 6.6 | 56.4; 5.5 | 55.8; 5.6 | 0; 756 |
| **VRAM set and RAM read ahead where a reply begins** | **49.0; 6.9** | **52.9; 6.1** | **57.5; 5.1** | **56.8; 5.3** | 633; 859 |
| both when the reply before ends | 46.7; 7.7 | 51.4; 6.5 | 56.7; 5.4 | 56.1; 5.5 | 392; 761 |
| knows the next 128 tokens, 8 moves a token | 50.3; 7.9 | 57.8; 6.2 | 65.0; 5.1 | 64.9; 5.2 | 0; 0 |
| **knows the next 128 tokens and has the read's moment** | **67.3; 4.2** | **70.5; 4.4** | **71.8; 4.1** | **71.1; 4.3** | 1,129, of them 246 read; 2,241 |

The five tuning sessions, on which the constants were chosen:

| rule | first 50 | first 200 | first 600 | all written | set; read ahead |
|---|---|---|---|---|---|
| the engine today | 48.4; 6.9 | 51.4; 6.5 | 52.8; 6.0 | 52.8; 5.9 | 0; 0 |
| VRAM set where a reply begins, by a count of each kind's uses | 53.8; 7.1 | 53.7; 6.5 | 54.4; 6.0 | 54.3; 5.9 | 528; 0 |
| the same, at most 512; at most 256 | 53.2; 7.1 / 51.4; 7.0 | 53.7; 6.5 / 53.3; 6.5 | 54.4; 6.0 / 54.2; 6.0 | 54.3; 5.9 / 54.1; 5.9 | 391 / 210 |
| set when the reply before ends | 53.9; 6.9 | 53.8; 6.4 | 54.5; 5.9 | 54.4; 5.9 | 496; 0 |
| the counts seeded from what the other four wrote | 57.8; 7.0 | 55.7; 6.5 | 55.3; 6.0 | 54.7; 5.9 | 783; 0 |
| set where a reply begins and where the kind changes | 56.1; 7.2 | 56.8; 6.6 | 57.1; 6.1 | 56.9; 6.0 | 1,531; 0 |
| RAM: read ahead for those named least, what was used lately stays | 48.4; 5.7 | 51.4; 5.8 | 52.8; 5.5 | 52.8; 5.6 | 0; 652 |
| the same, 16 arriving before each token | 48.4; 6.4 | 51.4; 6.1 | 52.8; 5.7 | 52.8; 5.7 | 0; 650 |
| VRAM set and RAM read ahead where a reply begins | 53.8; 5.8 | 53.7; 5.9 | 54.4; 5.5 | 54.3; 5.6 | 528; 657 |
| knows the next 128 tokens, 8 moves a token | 57.7; 6.6 | 60.8; 6.1 | 62.7; 5.7 | 63.4; 5.6 | 0; 0 |
| knows the next 128 tokens and has the read's moment | 67.1; 3.9 | 66.9; 4.7 | 67.1; 4.7 | 67.0; 4.7 | 701, of them 179 read; 2,345 |

By what came before the reply, and for the replies of fewer than 400 tokens taken whole
(`rules ... before`, `rules ... short`). VRAM's share; stood in for, %:

| | the engine today | VRAM set where it begins | VRAM set and RAM read ahead | knows the next 128 tokens and has the read's moment |
|---|---|---|---|---|
| real1 and real2, after a tail: first 50; first 200 | 33.3; 9.9 / 45.3; 7.1 | 50.5; 10.2 / 51.0; 7.3 | 50.5; 6.8 / 51.0; 6.3 | 59.8; 5.2 / 66.8; 5.3 |
| held-read, qa, chat, after a tail | 42.3; 7.2 / 53.0; 5.5 | 52.3; 7.2 / 58.1; 5.5 | 52.3; 6.4 / 58.1; 5.1 | 68.6; 3.4 / 73.2; 3.3 |
| held-read, qa, chat, after a long read | 48.1; 10.3 / 48.0; 8.3 | 51.4; 11.0 / 48.9; 8.6 | 51.4; 6.9 / 48.9; 6.6 | 63.5; 6.3 / 65.4; 6.1 |
| the five tuning, after a tail | 52.2; 5.8 / 54.1; 5.5 | 59.4; 6.0 / 57.3; 5.6 | 59.5; 4.4 / 57.3; 4.8 | 68.3; 3.6 / 67.6; 4.1 |
| the five tuning, after a long read | 45.6; 10.0 / 49.1; 7.4 | 46.9; 10.7 / 50.0; 7.7 | 46.9; 8.7 / 50.0; 7.0 | 59.3; 6.9 / 64.0; 6.4 |
| real1 and real2, the session's first reply | 30.5; 9.1 / 42.9; 7.3 | 30.0; 9.1 / 42.5; 7.3 (seeded: 54.7; 7.9 / 58.1; 6.7) | 30.0; 9.1 / 42.5; 7.3 | 64.8; 2.6 / 71.9; 3.6 |
| held-read, qa, chat, the session's first reply | 31.8; 8.9 / 40.2; 9.2 | 32.3; 8.9 / 40.4; 9.2 (seeded: 53.7; 8.5 / 48.7; 9.1) | 32.3; 8.9 / 40.4; 9.2 | 70.1; 2.8 / 69.9; 5.2 |
| **replies of fewer than 400 tokens, whole: real1 and real2** | **47.4; 6.8** | **50.7; 7.1** (at most 512: 51.4; 6.9) | **50.7; 6.6** | **68.1; 5.2** |
| held-read, qa, chat | 48.1; 7.2 | 50.5; 7.3 (50.3; 7.2) | 50.5; 6.3 | 67.6; 4.7 |
| the five tuning | 51.4; 6.7 | 53.4; 6.7 (53.5; 6.7) | 53.4; 6.1 | 66.7; 4.9 |

- **VRAM set where a reply begins: the first 50 tokens gain 14 points on the real
  sessions (32.8 to 47.1%), 6.5 on held-read, qa and chat, the first 200 gain 4.8 and 3.1,
  all written 0.6 and 1.0.** After a tail, the common case, 17 and 10 points of the first 50
  and 5.7 and 5.1 of the first 200. A reply of fewer than 400 tokens gains 2 to 4 points
  over its whole length.
- **The moment is worth to past knowledge what it is worth to the future's over 50 tokens,
  and half of it over 200.** The rule that knows the next 128 tokens gains 14.7, 9.2 and
  1.7 points (first 50, first 200, all) from setting VRAM where the reply begins; the count
  by kind gains 14.3, 4.8 and 0.6. With 8 moves a token and no set, knowing the future
  serves a reply's first 50 tokens no better than the count does with a set (45.9 for 47.1).
- **What is missing is the reply.** With its next 128 tokens known where it begins, a short
  reply has 67 to 68% of its picks in VRAM and 5% stood in for; with what is knowable 50 to
  53% and 6 to 7%; today 47 to 51% and 7%.
- **Most of the gain is in the largest leads**: at most 512 experts set give the first 200
  tokens 49.2% for 49.8 on the real sessions with 427 moves for 1,146; the first 50
  tokens need them all (40.1 for 47.1).
- **One count, of the thinking, is nearly the three** (47.5; 48.8; 57.2 for 47.1; 49.8;
  57.4 on the real ones). **Earlier replies' first 50 tokens are no better** (46.9; 47.9;
  57.1).
- **Before the read or after it**: set when the reply before ends, while the client runs
  the tool and the engine is idle, VRAM serves the first 50 tokens at 44.0% for 47.1 and
  the first 200 at 49.4 for 49.8. The read's own tokens count in `Recent`, and a set made
  after them has that too. Before the read costs reading: a long piece must then rank the
  thinking first, and the read tokens' picks in VRAM fall from 22.5 to 17.7% (held-read,
  qa, chat).
- **VRAM set also where the kind changes** gains 0.4 points of all written on the real
  sessions and 1.3 on the three others for 900 and 840 experts more a reply, set while
  the reply is written. By the constants that is 0.21 s for 0.14 s and 0.17 for 0.13.
- **Seeded from other sessions**, the session's first reply gains 21 to 24 points over its
  first 50 tokens and 8 to 15 over its first 200; real2, one reply of
  107 tokens, 54.6% for 39.9. Later it costs a session of another kind: chat 48.0% of all
  written for 49.7 unseeded, qa 61.4 for 62.3 (`q_session_*.log`). As the first study
  found.
- **RAM read ahead: a quarter of the start's stand-ins at best.** 9.7 to 7.4% over the
  first 50 tokens on the real sessions, 7.1 to 6.4 over the first 200, 5.7 to 5.6 over
  all, for 1,074 reads a reply; after a long read 10.3 to 6.9% (held-read, qa, chat). It
  depends on which experts leave: with RAM making room by its own rule 8.6%. And on when
  they arrive: 16 before each token, 8.9%; asked for before the read, 9.0%, as the read
  then pushes them out again. Knowing the next 128 tokens: 4.8%.
- **It can lose on a session of another kind**: on qa, whose five replies think about five
  different tasks, reading ahead for the experts the counts name least stands in for 9.0%
  of the first 50 tokens' picks for 6.6 today; keeping what was used lately, 7.2. That
  variant was added after seeing this session, which was held out.

### 4. Verdict: what to build, what it costs, what it gives

**Build, as a small step: VRAM set where a reply begins, at most 512 experts.**

- **In the engine** (`engine/src/qwen4.rs`; nothing here is built):
  - *The counts*: where `wrote` counts `written`, three counts an expert by the kind of
    the token, fading: 295 KB (98 KB with the thinking's alone). The engine does not know
    the kind; `server.rs` does, for its own lines, token by token: one setter.
  - *A step*: `trade` hands `tiers::trades` the `Recent`; it would hand it the score.
  - *The set*: at the first `step` after a `batch` (a server's prompt is several calls of
    `batch`, so `batch` does not know where a reply begins). In every layer `tiers::bulk`
    on the score among VRAM's experts and those the store holds, the 512 largest leads of
    all layers; `move_up` makes them, which packs over the CPU's threads and reads
    nothing for an expert RAM holds; the leavers go onto `left`, read back and not waited
    for, as `trade`'s do. `standing` and a piece's trades stay.
- **Moves**: 430 a reply on the real sessions and on the three others (1,150 and 630
  without the cap), 2.76 MB each from RAM: 0.06 s at 0.15 ms if made one after another
  (0.17 and 0.10 s), in a moment where a tail takes 1.2 to 1.9 s. And as many read-backs:
  1.2 GB of reads a reply (3.2 GB), behind the reply's first tokens, which ask the drive
  for 34 to 47 experts each themselves. The replay has every leaver back in RAM at once.
- **Points**:

  | | real1 and real2 | held-read, qa, chat |
  |---|---|---|
  | a reply's first 50 tokens | 32.8 to 40.1% (47.1 without the cap) | 42.5 to 48.1% (49.0) |
  | its first 200 | 45.0 to 49.2% (49.8) | 49.8 to 52.6% (52.9) |
  | a reply of fewer than 400 tokens | 47.4 to 51.4% (50.7) | 48.1 to 50.3% (50.5) |
  | all written | 56.8 to 57.3% (57.4) | 55.8 to 56.6% (56.8) |

- **In time, by the constants**: 0.27 s a reply on the real sessions for 0.06 s of
  moves (0.5 points over 1,067 tokens a reply); 0.10 s for 0.07 on the three others (0.8
  over 254). A reply of fewer than 400 tokens: 4 points, 2 ms a token, 22 tok/s to 23.
  Over a session under 1%.
- **512 is not a tuned constant**: the cap was looked at on every group at once.

**Do not build before more is known: RAM read ahead where a reply begins.** `Store::age`
for those that leave and `Store::prefetch` for those that come are there, and the same
counts name both. It gives no speed, costs 650 to 1,100 reads a reply (1.8 to 3.0 GB) of
which 400 to 650 spare a stand-in within the reply's first 200 tokens (those would have
been read behind it anyway), and gives 2.3 points of the first 50 tokens' picks only if
the drive has them in memory by the first token (0.8 at 16 a token). What a stood-in pick costs the output of a short reply is
not known: that number decides this.

**Do not build**: VRAM set at every change of kind (it pays for itself by the constants,
no more); the counts seeded from a file (one reply a session, and a loss on a session of
another kind); a count of earlier replies' first tokens (no better than the kinds'); the
set before the read as the only one (3 points less over the first 50 tokens, and it costs
reading).

**A result against the hope.** Nothing known where a reply begins makes a short reply as
fast as a long one. The short replies have 47% of their picks in VRAM in this replay; the
set gives 51%, knowing the reply 68%. At 0.5 ms a point that is 2 ms of the 10 that
separate them from it.

### 5. Seen on the way

- **With a set where a reply begins, a long piece no longer needs written experts ranked
  first** (`rules lend`): let a piece of 256 tokens or more trade by its own picks again,
  read its leavers back, and set VRAM where the reply begins. The read tokens after a
  session's first reply then find 54.1% of their picks in VRAM for 22.3% (held-read, qa,
  chat; the tuning sessions 56.4 for 26.6), and the replies 56.4% for 56.8 (54.2 for
  54.3), with 839 experts set a reply for 633. The engine measured long questions read no
  slower with written experts first (qwen4.rs), so the count may be worth little in time:
  `KEYHOLE_WRITTEN=0` on a build with the set is one rig job.
- **The counts' half-life does not matter to the start** (250 and 4,000 tokens: 47.0 and
  47.1% of the first 50 on the real sessions) and matters a little later: 57.9 and
  57.2% of all written for 57.4 at 1,000. That is the co-activation study's second,
  slower count again.
- **A set by `Recent` alone, at once, is worse than no set** (47.2; 50.4; 52.2 for 48.4;
  51.4; 52.8 on the tuning sessions): it is the count by kind that helps, not the moment.
- **With more experts in VRAM the gains are the same** (`rules today,start,512,ahead
  vram=3072`; the engine holds 3,013 at a context of 32,768 since main 39f168b). The
  real sessions, a reply's first 50 tokens, its first 200, all written: today 35.9; 48.4;
  60.7%, the set 51.3; 53.7; 61.5, at most 512 experts 43.0; 52.7; 61.4, knowing the next
  128 tokens with the read's moment 66.7; 72.7; 73.6.
- **After a long read the start's stand-ins are RAM's**: more than half of the experts a
  reply's first 50 tokens lack were in memory when the reply before ended, and reading
  ahead brings the share stood in for from 10.3 to 6.9%.

### Not tested

- Nothing on the rig. The replay has no clock: every expert set is in VRAM for the reply's
  first token, every leaver back in RAM at once, and unless a row says otherwise every
  expert read ahead is in memory at once. What 430 to 1,150 moves and as many read-backs
  do to a tail's time and to the drive in a reply's first tokens is not known.
- Never waiting is replayed with exact mode's picks. What a set or a read-ahead does to
  the mode's output is not known, nor what a stood-in pick costs a short reply.
- 0.5 ms a point is the real sessions' line across replies of different lengths
  (`results/qwen-kernels.md`); by this document's constants (8 and 47 us a pick) a point is
  0.19 ms, and the set then gains what its moves cost.
- Two of the real sessions are recorded, one of length, with no reply after a long
  read; the six the model wrote have short replies. The sessions of 2026-11-26 are known
  by their logs' counts only.
- The server's rule for a prompt it runs again whole, the drafting head, a smaller VRAM
  (the sixth session held 2,096 experts at its context of 65,536; the replay 2,560, and
  3,072 for four rows).
- A set spread over the read's layers or over the reply's first tokens (16 or 32 moves a
  token until it is done); a set made before the read for a tail and after it for a long
  read.
- The read-ahead's constants (which leave, how many) beyond the rows above; the
  half-life of the counts was not chosen on the sessions held out.
- No control was run.

## What a reply's start waits for, and RAM kept through a read

**Status:** research in the lab, 2026-11-27, on a question after the
release check (`results/qwen-check.md`). The replay of the study above, with a count of the
waits added, and the engine's own lines of counts and times. No engine change, no rig, no
model. Not repeated.

**In short.** Never waiting, the engine waits for a layer's heaviest pick if memory lacks it,
and for no other pick (qwen4_kernels.rs PICK, `wait` 1): about 1.2 layers a written token,
not the 17 to 25 that lack some pick. Each wait costs some 4.3 ms, not half a millisecond: in
the release check's session 5.73 ms a token of waiting over 1.20 waits a token, less the 0.6
ms a token waited when no heaviest pick is waited for. A rule by which a read takes only what
reads brought or what written tokens left 200 written tokens ago halves the waits of a reply's
first 50 tokens after a long read (3.40 to 1.69 a token on held-read, qa and chat; 2.99 to 2.23
on the tuning sessions), costs the read at most 3% more reads and later tokens nothing, and does
nothing after a short read, where a reply's start lacks what RAM let go while the reply before
was written. A short reply gains 0.2 to 0.3 ms a token on the real and the tuning sessions,
1.3 on held-read, qa and chat; a long one 0 to 0.3; a session 0 to 0.6. **Under 1 ms a token
on a real session's kind of short reply: no build.** The logs of real sessions bound it too: their short
replies wait 1.94 times a token after a long read and 1.77 after a short one.

```
C=<the repository>/results/cache   PYCPU=<the repository>/.venv/Scripts/python   OPENBLAS_NUM_THREADS=1 (one thread, outside rig.sh)
$PYCPU -I lab/qstart.py                                                          # the self-check
$PYCPU -I lab/qstart.py $C same                                                  # 8 s: the study's "engine today", to the digit
$PYCPU -I lab/qstart.py $C waits today,layered                                   # 23 s: section 1
$PYCPU -I lab/qstart.py $C waits today,layered,guard200,aside512                 # 52 s: section 2's main rows
$PYCPU -I lab/qstart.py $C waits guard50,guard200,guard800,guard3200,guardall    # 63 s
$PYCPU -I lab/qstart.py $C waits guardall,aside512,aside1024,aside2048,tguard200 # 72 s
$PYCPU -I lab/qstart.py $C waits layered,guard200 vram=3584                      # 21 s
$PYCPU -I lab/qstart.py $C waits lately,paced,lately200,set512                   # 43 s: the study's rules, their waits
$PYCPU -I lab/qstart.py $C waits early,early200 [vram=3584]                      # 23 s, 13 s
$PYCPU -I lab/qstart.py $C log $C/client/session-{3,4,5,6,7}.log ssd       # the engine's own waits, by reply
$PYCPU -I lab/qstart.py $C log $CHECK/a2-session-lean.server.log ssd             # the release check's session (qwen-lean)
#   CHECK=results/cache/qwen-check
```

The logs are `results/cache/qwen-warm/` (not shipped) (`w_*.log`, `log_*.log`).

**What was added to the replay** (`lab/qstart.py` `Ram`, `waits`). RAM by the store's rule
(lab/qkeep.py's `Faded`, which it is to the pick without a rule), and for every token the
picks memory lacked, the layers with one, and the layers whose heaviest pick it lacked (the
recorded picks put each layer's heaviest first). A prompt's piece either a token at a time,
as this document has replayed it, or **a layer at a time as qwen4.rs's batch reads it**: of a
layer, every expert the piece picks outside VRAM is in RAM before the layer is computed (those
RAM lacks read once for the piece; the layer's own stay), and once it is done all but the 158
the piece picked most make room first (`settle`'s `age`); its positions count their uses at the
end. The second is the row "today" of section 2, because it reads what the engine reads: a
read token asks the SSD for 12 to 19 experts there, for 33 to 39 a token at a time. The two
agree within half a point of the picks lacked except at the conversation's start. VRAM 2,560
experts and 8 moves a written token, RAM 8,642, the sessions and groups of the study.

### 1. The waits today

The replay as the study had it (a piece a token at a time). Of a reply's tokens: the picks
memory lacked, %; layers a token with a pick it lacked; layers a token whose heaviest pick it
lacked, which are the engine's waits:

| a reply's first ... tokens | real1 and real2 | held-read, qa, chat | the five tuning |
|---|---|---|---|
| **every reply**: 50 | 9.75; 24.8; **3.04** | 8.38; 23.5; **1.97** | 6.94; 20.5; **1.64** |
| 200 | 7.10; 20.3; 1.54 | 6.81; 20.1; 1.38 | 6.45; 19.5; 1.24 |
| 600 | 5.76; 17.4; 0.97 | 5.55; 16.9; 1.02 | 5.96; 18.3; 1.06 |
| the whole reply | 5.71; 17.3; 0.82 | 5.64; 17.1; 1.04 | 5.92; 18.2; 1.00 |
| **after a read of under 256 tokens**: 50 | 9.88; 24.6; 3.24 | 7.22; 21.2; 1.37 | 5.84; 18.1; 1.43 |
| 200 | 7.07; 20.1; 1.58 | 5.47; 17.1; 0.91 | 5.48; 17.4; 1.03 |
| 600 | 5.77; 17.4; 0.98 | 4.44; 14.2; 0.68 | 5.27; 16.8; 0.90 |
| **after a read of 256 or more**: 50 | | 10.27; 26.8; **3.29** | 9.99; 26.5; **2.81** |
| 200 | | 8.26; 23.4; 2.29 | 7.43; 21.5; 1.78 |
| 600 | | 6.84; 20.0; 1.78 | 6.15; 18.6; 1.27 |
| **at the conversation's start**: 50 | 9.10; 25.5; 2.02 | 8.91; 25.4; 1.54 | 9.48; 26.4; 1.77 |
| 200 | 7.34; 21.8; 1.33 | 9.23; 25.7; 1.41 | 9.65; 26.6; 1.65 |
| **replies of fewer than 400 tokens, whole** | 6.81; 19.6; 1.29 | 7.18; 21.0; 1.47 | 6.65; 19.9; 1.19 |

The picks lacked are the study's "stood in for" (9.7, 7.1, 5.8, 5.7 on the real ones), so the
replay is the study's. A reply's first 50 tokens wait 1.6 to 3.0 times a token; from its
600th token 0.7 to 1.2. After a long read the first 50 wait twice as often as after a short
one on the two groups that have both.

**Against the engine.** The engine's own count of these waits is its SSD share of a reply's
picks (`KEYHOLE_TURNS`, printed to 0.1%): never waiting, the only picks it reads and waits for
are layers' heaviest. Its running averages of "waiting for reads" (`KEYHOLE_TIMES`) give each
reply's milliseconds by difference. The release check's session, `qwen-lean` (3,800 experts in
VRAM, RAM locked):

| reply | the read before | tokens | waiting, ms a token | SSD, % (waits a token) | stood in for, % | ms a wait |
|---|---|---|---|---|---|---|
| 1 | 1,339, the conversation's start | 78 | 10.96 | 0.3 (1.44) | 8.7 | 7.6 |
| 2 | 2,107 | 78 | 8.30 | 0.3 (1.44) | 7.2 | 5.8 |
| 3 | 634 | 384 | 7.37 | 0.3 (1.44) | 7.5 | 5.1 |
| 4 | 32 | 169 | 5.46 | 0.3 (1.44) | 6.0 | 3.8 |
| 5 | 32 | 83 | 3.40 | 0.2 (0.96) | 5.7 | 3.5 |
| 6 | 157 | 193 | 3.62 | 0.2 (0.96) | 4.8 | 3.8 |
| 7 | 32 | 145 | 1.65 | 0.1 (0.48) | 4.5 | 3.4 |
| **all seven** | | 1,130 | **5.73** | **0.250 (1.20)** | | **4.8; 4.3 less the floor** |
| the five tasks (four lines) | 40 to 158, memory restored | 2,824 | 1.04 | 0.1 (0.48) | 2.2 to 3.6 | 2.2 |

- **The replay counts the engine's waits**: 1.19 to 1.26 a token on the tuning sessions'
  replies of fewer than 400 tokens with 2,560 experts in VRAM and 0.94 with 3,584, for the
  session's 1.20 with 3,800; on the
  real sessions 3 to 7 the engine's are 1.72 to 2.29 a token for replies of under 600 tokens
  and 0.64 to 0.78 for longer ones, the replay's 1.29 and 0.79 on the two recorded.
- **A wait is some 4.3 ms, not 0.5.** All of the session's waiting over its waits is 4.8 ms;
  with no heaviest pick waited for at all a token still waited 0.5 to 0.7 ms
  (`results/qwen-kernels.md`, the rule "none"), which leaves 4.3. A reply's own figure is 3.4
  to 7.6 ms (each SSD share is ±0.05 points, a sixth to a half of it), and it falls with what
  is stood in for: 7.6 ms at 8.7%, 3.4 at 4.5%, 2.2 in the tasks at 2.9%, some 0.6 to 0.9 ms a
  wait for every point. A read of 2.76 MB takes 0.42 ms alone at 6.5 GB/s: a waited read
  queues behind the reads of the experts stood in for, which never waiting reads in behind
  every layer (30 to 40 a token at a start, 80 to 110 MB). Counted as layers with any pick
  lacked, a wait would be 0.29 ms, but those are not what the engine waits for.
- So a reply's first 50 tokens after a long read wait 3 times a token, some 13 ms of a 30 ms
  token; from the 600th token on about 1, 4 ms.

### 2. RAM kept through a read

Each rule replayed on every group, a piece a layer at a time. Layers a token whose heaviest
pick memory lacked, over whole replies; then experts read from the SSD a read token, and the
experts a rule had to take against itself (`forced`: nothing else was left):

| rule | short replies after a long read: held-read, qa, chat; tuning | short after a short read: real; held; tuning | short replies, all | long replies (400 or more) | experts read a read token | forced |
|---|---|---|---|---|---|---|
| today, a piece a token at a time (the study's) | 2.30; 1.47 | 1.21; 1.03; 1.01 | 1.29; 1.47; 1.19 | 0.79; 0.81; 0.78 | 39.3; 33.1; 35.1 | |
| **today**, a piece a layer at a time | **2.35; 1.50** | **1.20; 1.10; 1.01** | **1.38; 1.57; 1.26** | **0.80; 0.83; 0.78** | 18.8; 11.9; 13.9 | |
| a read takes only what reads brought or what written tokens left 50 written tokens ago | 2.01; 1.43 | 1.18; 1.07; 1.02 | 1.35; 1.45; 1.26 | | 18.8; 12.8; 14.2 | 0; 0; 0 |
| **the same, 200** | **1.45; 1.30** | **1.16; 1.04; 0.93** | **1.34; 1.27; 1.18** | **0.80; 0.76; 0.73** | 18.3; 12.3; 14.1 | 11; 0; 0 |
| the same, 800 (3,200, and "never used by a written token": the same) | 1.44; 1.30 | 1.16; 1.08; 0.91 | 1.34; 1.29; 1.17 | | 18.0; 12.1; 14.0 | 799; 580; 389 |
| 512 slots for what reads bring, the rest for written tokens | 1.45; 1.26 | 1.18; 1.10; 0.96 | 1.35; 1.36; 1.23 | 0.82; 0.78; 0.76 | 18.4; 12.1; 14.2 | 0 |
| 1,024 slots; 2,048 | | | 1.39; 1.37; 1.28 / 1.47; 1.52; 1.46 | | 18.6; 12.3; 14.2 / 19.2; 12.6; 14.5 | 0 |
| 200 written tokens, a piece a token at a time | | | 1.26; 1.25; 1.13 | | 41.2; 61.2; 42.4 | 386; 183; 0 |

A reply's first tokens after a long read, today and with the rule of 200 (the picks lacked, %;
waits a token):

| | held-read, qa, chat: first 50; 200; 600 | the five tuning: first 50; 200; 600 |
|---|---|---|
| today, a piece a layer at a time | 10.51; 3.40 / 8.33; 2.33 / 6.88; 1.80 | 10.12; 2.99 / 7.42; 1.80 / 6.13; 1.28 |
| a read takes only what reads brought or what written tokens left 200 ago | 6.72; 1.69 / 6.08; 1.36 / 5.35; 1.15 | 8.43; 2.23 / 6.74; 1.47 / 5.71; 1.09 |
| 512 slots for what reads bring | 7.02; 1.69 / 6.26; 1.36 / 5.49; 1.16 | 8.52; 2.06 / 6.73; 1.42 / 5.78; 1.08 |

- **The thesis holds after a long read and has nothing to act on after a short one.** After a
  read of 256 tokens or more the rule halves the waits of the first 50 tokens on held-read, qa
  and chat and takes a quarter on the tuning sessions; a short reply's waits fall from 2.35 to
  1.45 and from 1.50 to 1.30 a token. After a read of under 256 tokens they fall by 0.04 to 0.08:
  such a read brings too few experts to push out what matters. What a reply's start lacks
  there was let go while the reply before was written (the study: 99.6% of it had been used by
  written tokens, 21% was in memory when the reply before ended).
- **It costs the read little and later tokens nothing**: 1 to 3% more experts read a read
  token on two groups and 3% fewer on the real ones (234 and 78 more a read, 0.1 s at 6.5 GB/s;
  135 fewer); from a reply's 601st token on, the same picks lacked and the same waits (0.68,
  1.17 and 0.70 a token). Read a token at a time the same rule would cost the read 5 to 85%
  more: it is the batch's going a layer at a time that leaves the read room (the
  premise).
- **200 written tokens is enough**: 50 keeps too little; 800 and more keep no more and leave
  the reads nothing else 389 to 799 times on a group's sessions.
- **The slots set aside are no better and cost the conversation's start**: 512 gives what 200
  written tokens give after a long read, a little less after a short one, and the first reply
  lacks 12.6 to 13.3% of its first 50 tokens' picks for 10.7 to 11.4, as the first prompt then
  keeps only 512 of its experts. More slots lose more.
- **With 3,584 experts in VRAM** (the release check holds 3,570 to 3,800): short replies 1.12 to
  1.09, 1.17 to 0.96 and 0.94 to 0.89 waits a token; after a long read 1.65 to 1.01 and 1.03 to
  0.93.

### 3. Verdict

By 4.3 ms a wait, the rule of 200 written tokens against today:

| | real1 and real2 | held-read, qa, chat | the five tuning |
|---|---|---|---|
| a short reply (under 400 tokens), ms a token | 0.04 waits: **0.2** | 0.30: **1.3** (3,584 in VRAM: 0.9) | 0.08: **0.3** (0.2) |
| of those, after a long read | none recorded | 0.90: 3.9 | 0.20: 0.9 |
| of those, after a short read | 0.04: 0.2 | 0.06: 0.3 | 0.08: 0.3 |
| a long reply | 0: 0 | 0.07: 0.3 | 0.05: 0.2 |
| a session, every written token | 0: 0 | 0.15: 0.6 | 0.07: 0.3 |

- **Under 1 ms a token on short replies of a real session's kind, so no build and no design.** Only
  held-read, qa and chat, whose short replies follow long reads more often, reach 1.3 ms, and
  0.9 with the release check's VRAM.
- **The logs of real sessions say the same** (`log ... ssd`, sessions 3 to 7, 153 replies): their
  replies of under 600 tokens wait 1.94 times a token after a read of 256 or more (16 replies,
  4,542 tokens) and 1.77 after a shorter one (49, 11,485). All a read can push out of a short
  reply is that 0.17 a token on a quarter of its tokens: 0.05 a token, 0.2 ms.
- If a wait's cost falls with what is stood in for (section 1), the rule's gains about double:
  0.2, 2.5 and 0.7 ms a short reply's token. Still under 1 ms on a real session's kind.

**What this rule is an instance of** (`docs/prior-art.md`, "Which expert leaves memory" and
"accesses of two kinds"): a replacement policy that keeps one class of accesses from flushing
another's working set. 2Q (Johnson and Shasha, 1994) keeps newcomers in a FIFO of their own so
that a scan does not flush the experts used again; segmented LRU (named there through
llama.cpp's history) has a probation and a protected segment, which the variant with slots
set aside is; S3-FIFO's small FIFO is the same idea; the two classes known in advance are
CLIC's two-class case; and VRAM already has it in this engine, where a piece's trades rank
what written tokens used first (`standing`). Nothing here is new.

### 4. Seen on the way

- **The engine waits for the heaviest wanted pick, not for the heaviest of those missing.**
  The server's line says "a reply never waits for the SSD but for a layer's 1 heaviest missing
  experts"; PICK marks as held the layer's first-ranked wanted expert (`order[0]`), so a layer
  whose heaviest pick memory holds waits for none of its missing ones.
- **RAM read ahead while the client runs the tool, kept through the read, is worth twice the
  rule.** The study rejected reading ahead when the reply before ends because the read pushed
  those experts out again (7.4% stood in for if they are all there at the first token, 9.0%
  if they come before the read). With the read taking neither them nor what written tokens left
  200 ago, short replies wait 1.20, 1.15 and 1.06 times a token for 1.38, 1.57 and 1.26 (0.96,
  0.88 and 0.80 for 1.12, 1.17 and 0.94 with 3,584 in VRAM), what the study's read-ahead gives
  with every expert there at the first token (1.17, 1.18, 1.04) and more than it gives at the
  drive's pace (1.29, 1.39, 1.16). It helps after short reads too (0.99, 0.91, 0.75 for 1.20,
  1.10, 1.01): it brings back what the reply before let go. By 4.3 ms a wait 0.8, 1.8 and 0.9 ms
  a short reply's token (0.7, 1.2, 0.6); priced by what is stood in for, 1.3, 3.5 and 1.6. It
  costs some 760 to 1,100 reads a reply (the study's count), which must come in the moments the
  engine is idle between a reply and its tool's result: the replay has no clock to say they do.
  Under the line by the first pricing, over it by the second; one rig job with
  `KEYHOLE_SSD_LOG` (`ssdprobe/ssdlog.py`) on the scripted session would say what a wait costs
  and what the drive does between replies.
- **The study's VRAM set where a reply begins adds waits** (1.44, 1.63, 1.28 a token for 1.38,
  1.57, 1.26): its leavers come back into RAM at once and push written experts out.
- **What the start study's "no speed" missed**: it priced RAM's side by a stood-in pick's CPU
  time, and a reply's start pays for its stand-ins in waits for the layers' heaviest picks,
  1.6 to 3.4 a token at some 4 ms each, which is where the session's fifth goes; but for RAM
  kept through a read it was nearly right, because what a short reply's start lacks after a
  tool's tail was lost while the reply before was written, not while the read went through.

### Not tested

- Nothing on the rig. The milliseconds a wait come from one session run's running averages
  and SSD shares printed to 0.1%; the floor of 0.5 to 0.7 ms from runs of 2026-11-26.
- The replay has no clock and exact mode's picks: never waiting's picks, the reads of the
  experts stood in for and when they arrive, and a read held from its start are not in it.
- The piece a layer at a time leaves out a long piece's read-ahead of each position's next
  guesses (`ahead`, aged when wrong) and the scratch's reads; both take RAM's slots during a
  read, so today's after-long-read starts may lack more than replayed.
- The rows after a long read rest on 6 replies of held-read, qa and chat and 3 of the tuning
  sessions; the two real sessions recorded have none.
- VRAM 2,560 and 3,584 only; RAM 8,642 only; the half-life and the 158 kept a layer as the
  engine has them.
- No control was run.
