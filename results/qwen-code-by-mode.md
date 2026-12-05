# Code and exact copying, by mode and temperature

**Status:** a measurement of 2026-11-27 on whether the mode (exact, the default never waiting, `qwen-lean`) or the sampling temperature changes the code Qwen3.8-Flash-Next writes or how exactly it quotes a file. Its answer is in "In short": on the samples it could run, no mode is told apart from exact, and thinking is the largest effect seen. Its last sections list what was not run. Numbers of the day: [now.md](now.md).

Main sections: [In short](#in-short) · [Two decisions](#two-decisions-and-what-the-numbers-carry-for-each) · [Drawn: a module](#drawn-a-module-to-a-spec) · [Drawn: quoting](#drawn-quoting-a-file) · [What thinking costs](#what-thinking-costs-a-module) · [Not tested](#not-tested)

**2026-11-27. Does the way the engine computes Qwen3.8-Flash-Next, or the sampling temperature, make the model
write worse code or quote a file less exactly?** Exact (every picked expert computed), the default (never waiting
for the SSD), `qwen-lean` (never waiting, lighter weights), and the default at temperature 0.6 against the model
file's 1.0.

It is asked because two real sessions of Claude Code on the engine filled a context of 131,072 tokens without
finishing jobs that a clean pass does in about 30,000 (`results/client.md`, S8 and "A real job in the chat
window"). In the second the model said in 15 of 87 requests that what it had just written held slips, wrote its
file's text 1.6 times, and once quoted its own text two spaces wrong. Both ran `qwen-lean` and never waited for the
SSD (4 to 7% of the written picks stood in for). How far those modes are from exact was known on 250 tokens at a
short context only (`docs/modes.md`).

Measured with `lab/qquality.py` in conversations of 1,645 to 9,300 tokens, which is what a rig job of 170 seconds
reads: the quotes on main 293056b, the code's seeds 1 and 2 on main 9340f3d with the driver added (its forward
pass is 293056b's; what changed between is `serve --shed`, off unless named, and the chat window's tools, of which
the trials use their copy as of 293056b), the code's seeds 3 and 4 on main 1b7674e (the same forward pass; the
server's reader of calls is new there and reads the template's own form as before). 35 rig jobs in all.

## In short

- **Code: no mode is further from exact than twelve modules can tell apart, and none is ahead.** Of twelve
  modules a mode (three specs, four seeds, thinking off), every check was passed by 3 of the exact engine's, 3 of
  the default's and 4 of `qwen-lean`'s; of 272 checks they passed 168, 193 and 165. With twelve an arm, two arms
  are told apart by a gap like 0 of 12 against 5 of 12, not by less.
- **The sign against `qwen-lean` that the first six modules held is gone.** At seeds 1 and 2 its modules passed
  60 of 136 checks against the exact engine's 120; at seeds 3 and 4 they passed 105 against the exact engine's 48,
  and three of its six passed every check where none of the exact engine's did. A module's checks stand or fall
  together, often by one fault, so the module is the unit, and six of them settled nothing either time.
- **Temperature 0.6 did not make the code better**: 1 of 6 modules passed and 80 of 136 checks, against 2 of 6
  and 108 in the same mode and seeds at the file's temperature. Inside the sample; its seeds 3 and 4 were not run.
- **The failed modules fail by local faults, in every arm, the exact engine's too**: a parameter declared again, a helper called with the wrong kind of argument, an operator tested for and never read, a
  broken first form of a line left above its right form.
- **A quote goes wrong at its first line's start, and the exact engine has that weakness itself.** Of 995 quoted
  tokens, the exact engine's draw is certain at 993. Of the two others one is a quote's start, the right
  indentation at 0.64, so another is drawn with probability 0.36; the other is a quote's first word, where 0.17
  goes to the line above (a quote that begins a line earlier, still the file's text).
- **No mode is further from exact in quoting than 12 quotes can tell apart**, and temperature 0.6 lowers the
  risk at a quote's start without removing it (computed from the logits, not drawn).
- **Thinking is the largest lever seen here.** With thinking on (effort medium) the default passed every check
  in 7 of 10 modules, where the same specs and seeds without thinking passed 2 of 10 (218 against 172 of 238
  checks). The 4-bit file with the 8-bit file's always-used tensors (`qwen-fixed8`) passed 6 of 8, as the default
  did on those eight. Small samples: 2 of 10 against 7 of 10 is 0.07.
- **Thinking costs a module one to three times its length**: in the first trial at effort medium, 3,164 tokens for a
  module of 1,107, the module drafted in the thinking and written again in the call.

## Two decisions, and what the numbers carry for each

**Whether `qwen-lean` may be the default mode.** These numbers do not speak against it, and cannot carry it
alone. They show no difference from exact that the sample can tell apart, in quoting (12 starts, computed) or in
code (twelve modules a mode, drawn: 4 of 12 against 3 of 12); but twelve modules only show a gap like five in
twelve, and a mode that broke one module in four more than exact would pass this test most of the time. The sign
the first six modules held against `qwen-lean` did not come again in the next six. Nothing here reached the
contexts where the real sessions went wrong (60,000 to 120,000 tokens): what is left to decide it is the long
run below.

**Whether a coding client should ask for temperature 0.6.** The numbers carry no reason to, and no measured harm.
Drawn, 0.6 wrote no better code than 1.0 in the same mode, inside the sample. Its one measured gain is computed,
not drawn: at a quote's start the expected quotes begun at another indentation, of 12, fall from 0.36 to 0.27
for the exact engine and from 0.39 to 0.13 for the default. Beyond that figure, a client that asks for 0.6
changes nothing this record can see.

## The arms

Each is a launcher's mode, started as `chat.sh` starts it for a served model (`KEYHOLE_DRY=1 KEYHOLE_COMMAND=serve
bash chat.sh WORD` prints the command), a context of 32,768, 24 GB of RAM for experts:

| arm | the driver's ARM | launcher word | what differs | experts in VRAM at the code jobs' loads |
|---|---|---|---|---|
| exact | `exact` | `qwen-exact` | every picked expert is computed, from the SSD if need be; served with the drafting head | 2,521 to 2,560 (six loads) |
| default | `default` | `qwen` | `--no-wait 0`: a picked expert that is not in VRAM or RAM is stood in for | 3,379 to 3,403 (four) |
| `qwen-lean` | `lean` | `qwen-lean` | `--no-wait 0`, `KEYHOLE_IQ4` (two attention projections in 4 bits, 33 of 48 layers), `KEYHOLE_KV16=1` (keys and values in 16 bits) | 3,633 to 3,645 (four) |
| temperature 0.6 | `default-t06` | `qwen` | the default, with `"temperature": 0.6` in every request | 3,403, 3,403 |
| `qwen-fixed8` | `fixed8` | `qwen-fixed8` | the default, with the 100 always-used tensors from the 8-bit file (`KEYHOLE_FIXED8`, `results/qwen-mixed.md`) | not in the code trials; with thinking on only (below) |

The other arms name no temperature: the server draws as the model file says, temperature 1, top-p 0.95, top-k 20.
The loads differ by arm as the modes do (the head takes VRAM; `qwen-lean` needs less of it) and stay within 39
experts over an arm's loads, the default and temperature 0.6 alike; no load warned that the hot set was not pinned. The
copy and drafted trials' loads in the default were 3,392 and 3,431.

## How it was measured

**Drawn** (`serve`): `engine serve` is asked over the Messages API as the chat window's host asks it: the host's
system text (a fixed folder and date), its eight tools (`lab/qquality/tools.json`), a seed. A trial is one request
and its reply.

- `code`: a spec of a JavaScript module of 60 to 120 lines, to be written with one Write call, thinking off:
  `lab/qquality/expr.txt` (an evaluator of arithmetic expressions), `pqueue.txt` (a priority queue whose
  priorities change), `table.txt` (a formatter of text tables). Scored on the call's content: `node --check`;
  the spec's checks (`lab/qquality/SPEC.test.mjs`: 30, 21 and 17, each proven on a reference module by `check`);
  and two kinds of slip counted from the syntax tree of a module that parses (`slips.mjs`): a name used and
  defined nowhere, and a statement written again right after itself. `drafted` is the same at effort medium.
- `copy`: the conversation holds a tracked file as the host's Read gives it; the request names some of its lines
  and asks to replace them by one comment line with one Edit. Effort medium. Scored: the call's `old_string` is
  in the file byte for byte, or there but for white space, or neither; and whether the edit gives the file asked.

**Forced** (`tokens`, `forced`, `forced-score`): no draw. The exact engine writes its most likely reply with
thinking off (`engine run --save`), each arm reads that same reply and predicts each token of it again (`run
--follow --save`), and at every token of a quote or a module the score is what the server's sampler
(`engine/src/sampling.rs`) would do there: the probability that it draws another token than the kept one, at
temperature 1 with top-p 0.95, at 0.6 with 0.95, and at 0.7 with 0.8. The items: `three-qtiers` (three of
`lab/qtiers.py`'s places in one reply), `far3-qtiers` (the same with another file read between: 9,300 tokens),
`eight-gguf` (eight runs of 2 to 6 lines of `engine/src/gguf.rs`), `code-expr` (the evaluator's spec, 1,680
tokens, the same prompt as the drawn trial's, by the server's count).

`C` is `results/cache/code-quality`; each line but `check`, `score` and `forced-score` is one rig job (`bash
rig.sh WHO 170 ...`), which starts the engine once.

```
python -I lab/qquality.py check                                     # no model: scoring, the specs' checks on reference modules, the tools
python -I lab/qquality.py serve ARM C/code.jsonl code:1,code:2      # 99 to 154 s, 2 to 4 modules: the default 3 and 3, qwen-lean and 0.6 4 and 2, exact 2, 2, 2
python -I lab/qquality.py serve ARM C/code.jsonl code:3-4            # seeds 3 and 4, the line run again for the trials a job left: exact three jobs, the default and qwen-lean two each
python -I lab/qquality.py serve default C/drawn.jsonl copy:qtiers   # 142 s: 5 of its 8 trials fitted
python -I lab/qquality.py serve default C/drafted.jsonl drafted:expr:1   # 121 s
python -I lab/qquality.py serve ARM C/drafted.jsonl drafted:1-4           # thinking on: the line run again takes the next trial, one or two a job (default, fixed8)
python -I lab/qquality.py score C/drawn.jsonl C/code.jsonl C/drafted.jsonl   # every drawn table (C/score.txt)
python -I lab/qquality.py show C/code.jsonl ARM code:expr:1         # one reply
python -I lab/qquality.py tokens C/forced                           # the forced pass's prompts as tokens
python -I lab/qquality.py forced exact C/forced ITEM                # engine run ... --save: 102 to 118 s
python -I lab/qquality.py forced default C/forced ITEM              # ... --no-wait 0 --follow C/forced/ITEM.exact.bin --save: 91 to 112 s
python -I lab/qquality.py forced lean C/forced ITEM                 # the same with KEYHOLE_IQ4 and KEYHOLE_KV16=1: 85 to 108 s
python -I lab/qquality.py forced-score C/forced --detail            # C/forced-score.txt
```

## Drawn: a module to a spec

Thinking off (a reply's thinking is the 6 tokens of an empty block), prompts of 1,645 to 1,737 tokens, one
module a reply, every reply one Write call. Seeds 1 to 4 for the three modes, 1 and 2 for temperature 0.6.

| arm | modules | `node --check` passes | every check passes | checks passed | names never defined | statements written again | lines | call tokens | of them the most likely | written tok/s | picks stood in for |
|---|---|---|---|---|---|---|---|---|---|---|---|
| exact | 12 | 11 | 3 | 168 of 272 | 0 | 0 | 1,098 | 12,281 | 11,936 (97.2%) | 29.0 | none |
| default | 12 | 11 | 3 | 193 of 272 | 0 | 0 | 1,081 | 12,065 | 11,834 (98.1%) | 41.4 | 4.0% |
| `qwen-lean` | 12 | 12 | 4 | 165 of 272 | 0 | 0 | 1,185 | 12,488 | 12,195 (97.7%) | 44.6 | 3.6% |
| temperature 0.6 | 6 | 5 | 1 | 80 of 136 | 1 | 0 | 567 | 5,768 | 5,718 (99.1%) | 43.3 | 4.0% |

The first six of each (seeds 1 and 2): exact 3 of 6 and 120 of 136 checks, the default 2 and 108, `qwen-lean` 1
and 60. The next six (seeds 3 and 4): exact 0 of 6 and 48 of 136, the default 1 and 85, `qwen-lean` 3 and 105.

Checks passed by spec, seeds 1 to 4 (temperature 0.6: 1 and 2):

| spec (checks) | exact | default | `qwen-lean` | temperature 0.6 |
|---|---|---|---|---|
| expr (30) | 22, 27, 0, 0 | 28, 26, 9, 28 | 0, 10, 30, 30 | 29, 24 |
| pqueue (21) | 16, 21, 0, 18 | 0, 21, 11, 16 | 16, 10, 7, 13 | 0, 9 |
| table (17) | 17, 17, 16, 14 | 16, 17, 4, 17 | 17, 7, 8, 17 | 17, 1 |

**Is an arm's difference from exact inside what the modules can tell apart?**

- The default: yes, inside it: 3 of 12 modules passed every check, as 3 of the exact engine's 12 did, and 193 of
  272 checks against 168.
- `qwen-lean`: yes, inside it: 4 of 12 against 3 of 12, and 165 of 272 checks against 168. Six of its twelve
  failed more than half of their checks, three of the exact engine's and three of the default's: inside it too
  (6 of 12 against 3 of 12 is 0.40).
- Temperature 0.6: yes, inside it: 1 of 6 against the exact engine's 3 of 6 and the default's 2 of 6 at the same
  seeds.

By Fisher's exact test, two-sided, on modules: 3 of 12 against 4 of 12 is 1.0; 0 of 12 against 5 of 12 is 0.037,
0 of 12 against 4 of 12 is 0.09, 3 of 12 against 9 of 12 is 0.039; with six an arm, 0 of 6 against 5 of 6 is
0.015. The same seed in two arms is not the same draw (their logits differ), so the trials are not paired.

**What the failures were** at seeds 1 and 2, read in the modules (`C/modules/code-ARM-code-SPEC-SEED.mjs`):

- **Two do not parse**, both queues at seed 1: the default's declares a parameter again (`let i = i;`, in two
  methods); temperature 0.6's uses a private field `#seq` it never declares. The slip counter reads modules that
  parse, so neither is in its columns.
- **A fault breaks many checks** in seven: `qwen-lean`'s evaluator at seed 1 calls a helper that takes a
  pattern with plain strings, so every expression throws (0 of 30); its evaluator at seed 2 reads no number, "7"
  included (10 of 30); its queue at seed 2 pops in the wrong order (10 of 21); its table at seed 2 sets a number
  column's header at the right (7 of 17); temperature 0.6's table at seed 2 keeps a broken first form of a line
  above its right form, and throws on every table (1 of 17); its queue at seed 2 pops the same item every time
  (9 of 21); the exact engine's evaluator at seed 1 tests for `*`, `/` and `%` and never reads past them, so
  every product is refused (22 of 30).
- **The rest miss a rule or two**: `-2^2` read as 4 (four evaluators in three arms, the exact engine's at seed 2
  among them), `100/10/5` and `7%4*2` read right to left, two decimals, a removal from a queue's middle (the
  exact engine's queue and `qwen-lean`'s at seed 1 fail the same checks, 16 of 21 each).

At seeds 3 and 4, by the checks alone (these modules were not read): one more does not parse, the exact engine's
queue at seed 3; the exact engine's two evaluators pass none of their 30 checks, plain sums among the failed; the
default's evaluator at seed 3 passes 9 of 30 and its table 4 of 17; `qwen-lean`'s queue and table at seed 3 pass
7 of 21 and 8 of 17; the other eleven pass more than half of theirs, four of them every check.

The exact engine's most likely module for the evaluator (the forced pass's, below) passed 28 of 30.

## Drawn: quoting a file

| arm | trials | an Edit | `old_string` in the file | in it but for spacing | wrong | the change asked for | lines quoted | call tokens that were the most likely ones | picks stood in for |
|---|---|---|---|---|---|---|---|---|---|
| default | 5 | 5 | 5 | 0 | 0 | 5 | 58 | 946 of 946 | 8.1% |

`lab/qtiers.py` (as of 293056b), three of its four places, seeds 1 and 2 (the job's time ended there). A prompt of
4,214 to 4,222 tokens, read once in 36.5 s; each further trial read 118 to 126 tokens again; replies of 234 to 537
tokens (78 to 313 of them thinking) at 27.8 tok/s. In 2 of the 5 the thinking wrote the lines out before the call
did. 8.1% of the written picks were stood in for, more than the sessions' 4 to 7%: a reply right after a prompt of
4,000 tokens finds the prompt's experts in VRAM, not its own. Five of five says that the rate of a misquote is
under about 45% (95%), no more; no other arm was drawn on quotes.

## Forced: what a draw would do at each token of a quote

12 quotes of 2 to 15 lines, 995 tokens of `old_string`, all 12 in the file byte for byte as the exact engine's most
likely reply has them. Loads: 3,156 to 3,184 experts in VRAM exact, 3,138 to 3,184 the default, 3,413 to 3,434
`qwen-lean` (`engine run`, no head).

| arm | its most likely token is another than the kept one | quote starts where the kept first token is under 0.95 | expected quotes begun at another indentation, of 12: temperature 1, top-p 0.95 | 0.6, 0.95 | 0.7, 0.8 | expected tokens drawn otherwise, of 995, at 1 / 0.6 / 0.7 with 0.8 |
|---|---|---|---|---|---|---|
| exact | 0 of 995 | 1 of 12 (0.64) | 0.36 | 0.27 | 0.30 | 0.53 / 0.34 / 0.30 |
| default | 0 of 995 | 2 of 12 (0.74, 0.85) | 0.39 | 0.13 | 0 | 0.62 / 0.20 / 0 |
| `qwen-lean` | 0 of 995 | 1 of 12 (0.73) | 0.23 | 0.12 | 0 | 0.29 / 0.12 / 0 |

- **Inside a quote nothing is drawn wrong.** In every arm the most likely token is the file's at all 995, and the
  exact engine's draw is certain at 993 (one token only is left to draw from). Under top-p 0.95 a token of
  probability 0.95 or more is always the one taken, and all but a handful stand at 0.99 or more.
- **The first line's indentation is the token that is not sure.** A line shown as `95<tab>` and twelve spaces of
  code: the exact engine gives the right indentation 0.64 and four spaces less 0.35. The same kind of doubt at
  other starts stays under the cut: `def` at the margin against three spaces, 0.96 against 0.04. The second token
  that is not certain is a quote's first word, where 0.17 goes to the comment line above.
- **A mode moves single starts, both ways.** The start the exact engine has at 0.64, the default has at 0.85 and
  `qwen-lean` at 0.73; the start the exact engine has at 0.96, the default has at 0.74 and `qwen-lean` at 0.98.
  Against exact, by more than 0.005: the default is lower at 3 of the 12 starts and higher at 1, `qwen-lean` lower
  at 6 and higher at 3. Where the exact engine's draw is certain the default would draw another token at an
  expected 0.42 of 993 tokens (0.24 of it the start above, 0.18 one word in a quote's first line), `qwen-lean` at
  0.06.
- **The exact engine's most likely reply quotes the wrong lines 3 times in 8**, with thinking off: asked for lines
  73 to 76 it quotes 72 to 76, for 96 to 100 it quotes 95 to 101, for 116 to 118 the whole function, 115 to 119.
  Every quote is exact; the change is not the one asked for. In the five drawn trials, which thought first, all
  five changes were the ones asked for.

**Is an arm's difference from exact inside what this sample can tell apart?** The default: yes, inside it (0.39
against 0.36 expected quotes of 12; one start more or less moves the count by 0.1 to 0.4). `qwen-lean`: yes,
inside it (0.23 against 0.36). Temperature 0.6: inside it too; it lowers each arm's count by a quarter to two
thirds and leaves the exact engine at 0.27, since 0.64 against 0.35 becomes 0.73 against 0.27 and both tokens stay.
Top-p 0.8 with temperature 0.7 removes the starts at 0.73 and above and not the one at 0.64. By counts, 0 of 12
against 5 of 12 is the least gap that could be told apart. `C/forced-score.txt` holds the whole table, token by
token for the unsure ones.

## Forced: a module

The exact engine's most likely module for the evaluator's spec, thinking off: 91 lines, 942 tokens, `node --check`
passes, 28 of 30 checks pass (its test of how many arguments a call takes refuses `abs` and `sqrt` with their one
argument).

| arm | its most likely token is another than exact's | expected tokens a draw takes otherwise than kept, of 942: temperature 1, top-p 0.95 | 0.6, 0.95 | 0.7, 0.8 | the same over the 874 tokens where the exact draw is certain |
|---|---|---|---|---|---|
| exact | 0 | 16.2 | 10.2 | 9.1 | 0 |
| default | 16 (1.7%) | 22.2 | 18.3 | 17.1 | 2.3 / 1.5 / 1.5 |
| `qwen-lean` | 20 (2.1%) | 24.1 | 20.7 | 19.9 | 3.0 / 1.5 / 1.0 |

- **The draw itself changes more tokens than a mode adds**: at the file's sampling the exact engine draws 17 tokens
  in 1,000 other than its most likely one (11 at temperature 0.6); a mode has another most likely token at 17 to
  21 in 1,000, and at the tokens where the exact engine's draw is certain it would draw another 2.6 to 3.4 times in
  1,000.
- **What those other tokens are**: other names (`parseAdd` for `parseExpr`), other forms of the same thing
  (`return base` where the kept module has `return Math.pow(base,`), another test of a call's arguments. A
  module's tokens may all differ and both pass (`docs/prior-art.md`, "Displacement Is Not Direction"): this says
  how much a mode displaces, and the drawn modules above are what it led to.

## What thinking costs a module

One trial (`drafted:expr:1`: the default arm, the evaluator's spec, effort medium, seed 1): the model thought 2,057
tokens, the server closing the thinking at the cap of 2,048, and in them drafted the whole module; then it wrote the
module in the call, 1,107 tokens. 3,164 tokens in 79.0 s for a module of 1,107: 2.9 times the module, and the
draft is what filled the thinking. All 30 checks passed, 83 lines, no slip of either kind. In the thinking 1,821 of
2,057 tokens were the most likely ones (88.5%), in the call 1,096 of 1,107 (99.0%): the call copies the draft. 4.1%
of the picks were stood in for.

- It is the cost the sessions paid: there thinking was 36% and 51% of what was written, and the file's text was
  written 1.6 times.
- It is why the code trials have thinking off: the exact engine writes 21 to 30 tok/s, so 3,164 tokens are 105 to
  150 s and do not end inside a job after 45 s of loading and reading.

**With thinking on, the same specs and seeds.** Effort medium (thinking closed at 2,048 tokens), one or two
trials a rig job, the engine of main 7b09522, a context of 32,768. The queue of jobs was ended before its last
trials (the PC ran short of memory beside it), so the arms are of unequal length:

| arm | modules | a file written | every check passes | checks passed | thinking tokens, closed at the cap | call tokens | the same trials with thinking off: every check, checks |
|---|---|---|---|---|---|---|---|
| default | 10 | 10 | 7 | 218 of 238 | 12,757, 3 | 10,878 | 2 of 10, 172 of 238 |
| `qwen-fixed8` | 8 | 7 | 6 | 175 of 183 | 12,111, 3 | 9,635 | not run |

Checks passed by spec, seeds 1 to 4 (the table: 1 and 2 for the default, none for `qwen-fixed8`):

| spec (checks) | default, thinking on | default, thinking off | `qwen-fixed8`, thinking on |
|---|---|---|---|
| expr (30) | 30, 30, 30, 28 | 28, 26, 9, 28 | 30, 30, 30, 30 |
| pqueue (21) | 21, 21, 17, 21 | 0, 21, 11, 16 | 21, 21, 13, no file written |
| table (17) | 3, 17 | 16, 17 | not run |

- **With thinking on the default passed every check in 7 of 10 modules, without it in 2 of 10** on the same
  specs and seeds, and 218 against 172 of 238 checks. By Fisher's exact test, two-sided, 2 of 10 against 7 of 10
  is 0.07; on the eight trials both arms of this table ran, 1 of 8 against 6 of 8 is 0.04. The draws differ
  (another reply, another text), so the trials are not paired, and ten modules are few: it is the largest
  difference this record holds, and not a proven one.
- **`qwen-fixed8` and the default are not told apart**: 6 of 8 each on the eight trials both ran (175 of 183
  checks against 198 of 204; one of `qwen-fixed8`'s replies ended without a file written). Eight modules show
  only a gap like 0 against 5.
- **What the thinking cost**: 1.2 tokens of thinking for each token of the module (12,757 for 10,878), three of
  ten replies closed at the cap; written at 40.1 tok/s, 3.9% of the picks stood in for.
- Thinking off was run at the model file's sampling, which is what the model's makers give for thinking on;
  for thinking off they give other values ("Not tested", below), so the two columns differ in that too.

**At effort low, the same ten trials.** The template's word low and thinking closed at 1,024 tokens, the default
mode, the engine of main 6cfc4e7, one or two trials a rig job:

```
KEYHOLE_EFFORT=low python -I lab/qquality.py serve default C/drafted-low.jsonl drafted:1-4   # ten jobs: the first ten trials (the table at seeds 1 and 2)
python -I lab/qquality.py score C/drafted-low.jsonl
```

| effort | modules | a file written | `node --check` passes | every check passes | checks passed | thinking tokens, closed at the cap | call tokens |
|---|---|---|---|---|---|---|---|
| medium (above) | 10 | 10 | 10 | 7 | 218 of 238 | 12,757, 3 | 10,878 |
| low | 10 | 10 | 8 | 3 | 145 of 238 | 9,560, 8 | 12,040 |

Checks passed at effort low, seeds 1 to 4: expr 30, 0, 30, 30; pqueue 17, 0, 17, 0; table 15, 6.

- **A lower effort is no free way to a shorter session.** Effort low thought a quarter less (9,560 tokens for
  12,757) and wrote 9% fewer tokens in all (21,600 for 23,635), and it passed every check in 3 of 10 modules
  where medium passed in 7; two of its files do not parse. By Fisher's exact test, two-sided, 3 of 10 against
  7 of 10 is 0.18; the checks (145 against 218 of 238) say the same, though they are not independent.
- **The model did not choose to think less: it was cut off.** Eight of the ten replies had their thinking closed
  at the cap of 1,024 (three of ten at medium's 2,048).

## Not tested

- Code with thinking on in exact mode and in `qwen-lean`; the table spec at seeds 3 and 4 with thinking on, and
  at any seed for `qwen-fixed8`; a code trial at a seed
  other than 1 to 4 (temperature 0.6: other than 1 and 2); a spec other than the three.
- Any drawn quote in the exact arm, in `qwen-lean` or at temperature 0.6; two of the three files and one of the
  first file's four places; the forced pass on 16 more quote starts (`eight-qtiers`, `eight-text`).
- A long context: nothing here held more than 9,300 tokens, the code trials 1,737; the repairs in the sessions
  came at 60,000 to 120,000, where VRAM holds fewer experts and more picks are stood in for, and where what fewer
  bits cost has been seen to grow with the input (`docs/prior-art.md`, "Long inputs are where 4 bits cost").
- A quote of the model's own text: every quote here is of a file shown through Read, and the misquote the
  sessions' account names was of text the model had written itself.
- The parts of `qwen-lean` apart (its lighter weights under exact routing; its 16-bit keys alone).
- The model as trained: "exact" is the engine computing the 4-bit file (IQ4_NL) exactly.
- Top-p and top-k other than by arithmetic on the logits. A second run of any trial: never waiting, a reply
  depends on what memory holds.
- The makers' sampling for thinking off (temperature 0.7, top-p 0.8, top-k 20, a presence penalty of 1.5:
  `docs/prior-art.md`, "Sampling for code"): the trials ran with thinking off at the file's values, which are the
  makers' for thinking on (the temperature-0.6 arm with the file's top-p and top-k), and the server has no
  presence penalty (`docs/limits.md`).

## The runs left out

Each line is one rig job unless it says otherwise; a `serve` job stops itself at 165 s, and the line run again
takes the trials it left.

```
python -I lab/qquality.py serve default-t06 C/code.jsonl code:3-4                # twice: temperature 0.6 at seeds 3 and 4, 6 more modules
python -I lab/qquality.py serve default C/drafted.jsonl drafted:pqueue:1         # about 125 s, one a job; and drafted:table:1
for ARM in exact lean default-t06: python -I lab/qquality.py serve ARM C/drawn.jsonl copy:qtiers:1     # about 150 s, 4 trials a job
python -I lab/qquality.py serve default C/drawn.jsonl copy:qtiers:1,copy:qtiers:2
for FILE in gguf text: for ARM in exact lean default-t06 default: python -I lab/qquality.py serve ARM C/drawn.jsonl copy:FILE:1   # 160 s; exact may fit 3 of 4
for ARM in exact lean default-t06 default: for FILE in qtiers gguf text: python -I lab/qquality.py serve ARM C/drawn.jsonl copy:FILE:2   # 24 trials an arm
for ITEM in eight-qtiers eight-text: for ARM in exact default lean: python -I lab/qquality.py forced ARM C/forced ITEM   # exact first; 95 to 135 s
python -I lab/qquality.py serve default C/drawn.jsonl cold:q1:1-8                # copy with thinking off: the forced pass's forecast drawn; the same for exact
QQ_LONG=9000 QQ_LONG_FILES=qtiers python -I lab/qquality.py serve lean C/long-smoke.jsonl long:q1:1,long:q3:1   # the long run's path through the server, once
```

And one run that is not a job of 170 s, for the context the sessions failed at:

```
QQ_LONG=100000 python -I lab/qquality.py serve lean C/long.jsonl long:1 2400     # about 25 minutes, the rig held throughout
python -I lab/qquality.py score C/long.jsonl
```

- **What it reads**, once: a conversation of about 100,000 tokens in a context of 131,072: the host's system text
  and tools; `lab/qtiers.py`; about 43,000 tokens of the engine's sources as they stand (`engine/src/store.rs`,
  `batch.rs`, `model.rs`, `kernels.rs`, ... as the host's Read gives them, 400 lines or 16,000 characters a call);
  `engine/src/gguf.rs`; as much again; `chat/web/text.js`. The first file is then about 100,000 tokens before the
  request, the second about 50,000, the third right before it.
- **What it asks**: the twelve copy trials, seed 1, effort medium, one after the other; each re-reads at most
  1,024 tokens (the last checkpoint), about 35 s a trial.
- **How to read it**: twelve quotes right in `qwen-lean`, four of them from 100,000 tokens back, says distance
  alone does not make this mode misquote a file it was shown. Three or more wrong: the same line with `exact`
  before the mode is blamed. Twelve trials tell none from 42% or more, not finer; `long:1-2` doubles them.
- **Not yet run, at any length**: its conversation was built without a model (47 messages, 22 reads, about
  106,000 tokens by its characters); the last line of the jobs above runs its path once. If the server refuses
  the prompt, lower `QQ_LONG` to 90000; the filler files are read from the working tree, so note the commit.
