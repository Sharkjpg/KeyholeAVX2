# The yardstick for Qwen3.8-Flash-Next against Qwen3.8-27B

**Status:** The yardstick for the big model against its dense sibling (2026-11-25): how a task is put to them, 44 development tasks answered by the sibling, and the big model's first answers through `engine serve`. No test set was answered, and nothing was repeated. Numbers of the day: [now.md](now.md).

Rule 2's pair is now Qwen3.8-Flash-Next (the big model) and its dense sibling Qwen3.8-27B
(the control, all in VRAM on llama.cpp, 31.8 tok/s: `results/qwen.md`). This is the
yardstick's port: how a task is put to these models, settled on development tasks with the
control alone, what the control scores, and the big model's first answers through `engine
serve` (last section but two). No test set has been answered. Work of
2026-11-25; not repeated. Testing on llama.cpp stopped there, the control having been
tested enough, after two development rounds, 44
tasks, about 25 minutes of rig.

**In one line: in 44 development tasks the 27B gave not one wrong answer.** Every failure
was a reply still checking itself at the limit, and in all but one of those the right
answer already stood in the reply. No level tried showed real mistakes. The big model,
on five of those tasks at three efforts, solved all fifteen too, in about twice the
control's wait exact (34 to 41 s a task against 19.5) and 25 to 31 s never waiting for
the SSD, with the same answers.

`C` below is `results/cache/tasks/qwen`, `W` the repository; give paths to Python as `C:/...`.

```
M27=W/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q3_K_XL.gguf
MF=W/models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf    # its template, its vocabulary (MFLASH in results/README.md)
S=W/tools/llama.cpp/b12675-vulkan/llama-server.exe
MFLASH=$MF; WARMQ=W/results/cache/qwen-engine/warm-wiki-1200.bin                       # the big model on our engine
```

## How a task is put to them

| | Choice | Why |
|---|---|---|
| chat format | Flash-Next's own template for both: llama-server gets it with `--jinja --chat-template-file` (taken from `MF`'s metadata), the 27B serves as tokenizer | the 27B's file carries another template; the two files have the same tokens, merges, pre-tokenizer and end token (248046 `<\|im_end\|>`) (`tasks.py vocab`), and the engine renders this template token for token as llama.cpp does (`results/qwen.md`) |
| message | the task's question as the user's only message, the same words as for gpt-oss; no system message of ours | both models asked in the same words |
| thinking | on | off does not shorten the reply: the 27B writes the same column-by-column work into its answer instead (4 of the first 5 development tasks cut at 500 tokens, `dev-q27b-flashtmpl-none-500-0.bin`) |
| effort | low: the template adds "Reasoning effort is set to low. Keep your thinking brief ..." to the system message | the shortest the template offers; medium (no line) was no shorter on the three tasks tried: 348, 421 and 967 tokens against 343, 431 and 639 at low (all solved) |
| sampling | the most likely token (temperature 0), each prompt from an empty cache (`cache_prompt` off) | as the engine's `answer` does; a run repeats |
| reply limit | 1500 tokens | 500 cuts most replies (below); prompts are 63 to 235 tokens, so a prompt and its reply stay under 2,050 positions, past which the engine does not yet attend as the model does (`results/qwen.md`) |
| judging | `lab/tasks.py`'s, on what follows the last `</think>` (the prompt ends with `<think>`); no `</think>` is "malformed", the limit reached is "cut off" | as for gpt-oss, whose answer follows its final channel |

A greedy reply under the limit is the same at any higher limit, so one run at 1500 scores
at every limit below it.

## The development set: never wrong, only too long

The seven families at `test1`'s levels, from the yardstick's development seed (the same 28
questions as in the old `dev.json`; none in `test1` or `test2`):

```
python lab/tasks.py make dev 4 C/dev.json mul:9 add:5 word:9 sort:9 count:9 dates:3 reverse:3
python -I lab/tasks.py vocab M27 MF C/vocab.json                                    (rig job)
python -I lab/tasks.py tokenize-qwen S M27 MF C/dev.json low C/dev-low.bin          (rig job, 10 s)
SECS=120 WHO=qwen-quality ANSWER="python -I lab/tasks.py llama" bash lab/answer.sh M27 S C/dev-low.bin C/dev-... 1500
python -I lab/tasks.py score C/dev.json C/vocab.json 1500 27b=FILES
```

FILES: the answers came in three runs, in task order: `pilot-q27b-flashtmpl-low-1500.bin`
(tasks 0 and 1), `pilot2-q27b-flashtmpl-low-2000-0.bin,-1.bin` (2 to 6, all under 1500
tokens), `dev7on-q27b-flashtmpl-low-1500-0.bin` to `-6.bin` (7 to 27). 31.0 tok/s
written, the server up in 5 s, 10 jobs of 120 s.

| 28 tasks, effort low | Solved | Wrong | Cut off |
|---|---|---|---|
| limit 500 | 10 | 0 | 18 |
| limit 1000 | 20 | 0 | 8 |
| limit 1500 | **24, 86%** (69% to 94%) | **0** | 4 |

| Family (4 tasks each) | Reply tokens | Solved at 500 / 1000 / 1500 |
|---|---|---|
| mul:9 (6 by 6 digits) | 834, 868, 1093, 1500+ | 0 / 2 / 3 |
| add:5 (three of 13 digits) | 1019, 1500+, 1500+, 1500+ | 0 / 0 / 1 |
| word:9 | 276, 327, 343, 398 | 4 / 4 / 4 |
| sort:9 (25 numbers) | 685, 703, 708, 710 | 0 / 4 / 4 |
| count:9 (80 letters) | 431, 460, 470, 1490 | 3 / 3 / 4 |
| dates:3 | 501, 600, 639, 1088 | 0 / 3 / 4 |
| reverse:3 (9 letters) | 69, 82, 135, 568 | 3 / 4 / 4 |
| all | mean 732, median 685 | 10 / 20 / 24 |

- **Not one wrong answer in 28.** Every failure is a reply still reasoning at the limit.
  The 27B checks its work two or three times even at effort low: the cut multiplication
  had the right product, 309,805,872,180, at about token 1,100 and was cut in a third
  check; the additions re-add column by column and find their own slips.
- So on these levels the yardstick measures how soon a model reaches an answer, not
  whether it is right, and cannot show the big model's answers to be better. The levels
  had to rise until the control makes real mistakes: the second round.

Where the right answer first stands in each reply (`tasks.py table`, "right_at"), against
the reply's length: about half way, the rest is checking.

| Family | Right answer stands after (tokens) | Reply (tokens) |
|---|---|---|
| mul:9 | 411, 463, 541, 763 | 834, 868, 1093, 1500+ |
| add:5 | 112, 974, 1341, never | 1019, 1500+, 1500+, 1500+ |
| word:9 | 258, 306, 324, 377 | 276, 327, 343, 398 |
| sort:9 | 261, 267, 267, 269 | 685, 703, 708, 710 |
| count:9 | 301, 392, 425, 435 | 431, 460, 470, 1490 |
| dates:3 | 366, 375, 492, 590 | 501, 600, 639, 1088 |
| reverse:3 | 48, 48, 59, 111 | 69, 82, 135, 568 |

(Each column sorted on its own. The addition at 112 is real: it wrote the right sum at
once and checked it for 900 tokens.)

## The second round: harder levels, still never wrong

Two tasks per level, the same seed, the levels raised where the first round was solved and
lowered for addition (the costliest). All 16 ran (7 jobs of 120 s).

```
python lab/tasks.py make dev 2 C/dev2.json reverse:6 reverse:9 word:14 sort:10 count:10 dates:5 mul:10 add:3
python -I lab/tasks.py tokenize-qwen S M27 MF C/dev2.json low C/dev2-low.bin                        (rig job)
SECS=120 WHO=qwen-quality ANSWER="python -I lab/tasks.py llama" bash lab/answer.sh M27 S C/dev2-low.bin C/dev2-q27b-flashtmpl-low-1500 1500
python -I lab/tasks.py score C/dev2.json C/vocab.json 1500 27b=C/dev2-q27b-flashtmpl-low-1500-0.bin,...,-7.bin
```

| Level (2 tasks each) | Solved at 1000 / 1500 | Wrong | Cut at 1500 | Malformed | Reply tokens | Right answer stands after |
|---|---|---|---|---|---|---|
| reverse:6 (20 letters) | 2 / 2 | 0 | 0 | 0 | 222, 262 | 188, 227 |
| reverse:9 (40 letters) | 0 / 0 | 0 | 2 | 0 | 1500+, 1500+ | 457, 617 |
| word:14 (15 steps) | 2 / 2 | 0 | 0 | 0 | 395, 429 | 377, 408 |
| sort:10 (30 numbers) | 2 / 2 | 0 | 0 | 0 | 875, 885 | 313, 317 |
| count:10 (100 letters) | 0 / 2 | 0 | 0 | 0 | 1136, 1409 | 613, 778 |
| dates:5 (2,000 to 8,000 days) | 0 / 2 | 0 | 0 | 0 | 1314, 1450 | 758, 1045 |
| mul:10 (7 by 7 digits) | 0 / 1 | 0 | 1 | 0 | 1282, 1500+ | 616, 688 |
| add:3 (three of 8 digits) | 2 / 2 | 0 | 0 | 0 | 428, 646 | 107, 385 |
| all 16 | 8 / 13 | **0** | 3 | 0 | mean 952, median 1136 | |

- Harder levels make the replies longer, not wrong. The three cut replies all had the
  right answer standing, at 457, 616 and 617 tokens.
- The test of a usable level (wrong on a third to a half of the tasks at 1500, median
  reply under about 700 tokens) is met by no level of the seven families: none gave a
  single wrong answer, and above test1's levels most replies run past 700.
- Not run: a third round of the same size on the five families the yardstick has but never
  used (elements, shuffle, lies, order, program; `C/dev3.json` holds its 16 tasks, nothing
  answered). It was withdrawn from the queue before it ran when testing was stopped.

## What this says about Rule 2 on this pair

- On these families the control does not make mistakes; it only runs long. On any test set
  built from them, the big model could be shown better only by finishing more replies
  within the limit, which is a difference in length, not in answers.
- The room for that is small. At 1500 tokens the control solved 37 of 44 (24 of 28 at
  test1's levels): at equal tokens the big model can gain at most the 7 tasks (4 of 28)
  the control ran out on, and must lose none.
- Read at equal seconds (31 against 17 tok/s: 1500 tokens for the control, 823 for the big
  model), a big model as long-winded as the control would lose: the control's own replies
  judged at 823 tokens solve 18 of 28 (64%) and 6 of 16 (38%), against 24 and 13 at 1500.
  To tie there, the big model has to reach its answers in about half the control's tokens.
- So the arithmetic and string yardstick, which separated gpt-oss-120b from gpt-oss-20b by
  10 to 20 points, will most likely show no difference in answers between these two, at
  any limit, unless the big model is the one that errs. A yardstick for this pair needs
  tasks on which a model that checks its own work still fails: knowledge, which grows with
  the weights a model holds (the big model's experts alone are 120.8 billion weights,
  48 x 512 x 3 x 1,638,400, `docs/qwen4exp.md`; the control has 27.3), or long chains of
  state. Untested here.

## Where the answers are

All in `results/cache/tasks/qwen` (`C`), the engine's sequence files (u32 count, then per
reply u32 length and its tokens, the end token left out), each with a `.log` of its job:

| Run | Tasks | Files |
|---|---|---|
| round 1, low, 1500 | `dev.json` | `pilot-q27b-flashtmpl-low-1500.bin`, `pilot2-q27b-flashtmpl-low-2000-0.bin`, `-1.bin`, `dev7on-q27b-flashtmpl-low-1500-0.bin` to `-6.bin`, in that order; per task: `dev-q27b-flashtmpl-low-1500.jsonl` |
| round 2, low, 1500 | `dev2.json` | `dev2-q27b-flashtmpl-low-1500-0.bin` to `-7.bin`; per task: `dev2-q27b-flashtmpl-low-1500.jsonl` |
| thinking off, 500 | `dev.json` (first 5) | `dev-q27b-flashtmpl-none-500-0.bin`, scored with `vocab-none.json` |
| effort medium, 1500 | `effort4.json` (3 of 4 ran) | `effort4-q27b-flashtmpl-medium-1500.bin` |
| prompts | | `dev-low.bin`, `dev-medium.bin`, `dev-xhigh.bin`, `dev-none.bin`, `dev2-low.bin`; each with the template it was made with (`.server.jinja`) |

The per-task lines (`tasks.py table`) hold the whole reply as text, its tokens, its verdict
at 1500, and after how many tokens its final answer ("answer_at") and the right answer
("right_at") first stand in it. `score` reads one run at several limits:
`27b=FILES 27b@1000=FILES`; for equal seconds give the slower model its share, e.g.
`flash@823=FILES` against `27b=FILES` at 1500 (1500 x 17 / 31).

## The big model through `engine serve`: five tasks at three efforts

Qwen3.8-Flash-Next on our engine, exact, through `engine serve` (main `a26d29f`, a context of
32,768), on five development tasks the control solved at effort low in under 1,000 tokens:
the first task of five families (`dev.json` 0, 2, 3, 4, 5). Each task is the request
`{"messages": [{"role": "user", "content": QUESTION}], "reasoning_effort": EFFORT,
"max_tokens": 1500, "temperature": 0, "stream": true}`, judged by the token files' judge on
the content the server read after the reasoning. A run of 2026-11-25, 9 rig jobs
of at most 170 s (a build, a check, 7 of answering of 75 to 138 s: about 12 minutes of rig).

```
python -I lab/tasks.py chat-requests C/dev.json 0,2,3,4,5 C/serve5-requests.json low=C/dev-low.bin medium=C/dev-medium.bin high=C/dev-xhigh.bin
engine servecheck MFLASH C/serve5-requests.json C/serve5-requests.bin                              (rig job, 2 s)
PY=python WHO=qwen-quality bash lab/serve-tasks.sh C/dev.json 0,2,3,4,5 low,medium,high C/serve5-flash-exact.jsonl MFLASH WARMQ --ctx 32768
python -I lab/tasks.py chat-score C/dev.json C/serve5-flash-exact.jsonl C/dev-q27b-flashtmpl-low-1500.jsonl
```

**The same prompts as the control's:** the server renders all 15 requests as the tokens
llama.cpp made for the control (`15 of 15 requests give the tokens llama.cpp's server
gives`). "high" is the template's xhigh: the server takes it so, and the tokens equal
llama.cpp's xhigh prompts.

| 5 tasks | Solved | Wrong | Cut off | Malformed | Tokens to the right answer | Tokens to the end | Seconds to the right answer | Seconds a task |
|---|---|---|---|---|---|---|---|---|
| Flash-Next, low | 5 | 0 | 0 | 0 | about 2,275 | 2,983 | 128 | **34.4** |
| Flash-Next, medium | 5 | 0 | 0 | 0 | about 1,786 | 3,826 | 99 | 40.9 |
| Flash-Next, high (xhigh) | 5 | 0 | 0 | 0 | about 1,671 | **2,849** | 105 | 35.5 |
| control (27B on llama.cpp), low | 5 | 0 | 0 | 0 | 1,886 | 2,957 | 61 (computed) | **19.5** |

| Tokens to the end (right answer at) | mul | word | sort | count | dates |
|---|---|---|---|---|---|
| Flash-Next, low | 920 (402) | 337 (332) | 628 (494) | 421 (386) | 677 (661) |
| Flash-Next, medium | 795 (406) | 375 (359) | 797 (301) | 1185 (250) | 674 (470) |
| Flash-Next, high | 591 (327) | 360 (330) | 577 (259) | 618 (281) | 703 (474) |
| control, low | 834 (411) | 343 (324) | 710 (267) | 431 (392) | 639 (492) |

- **All 20 solved.** On tasks this easy the two models cannot be told apart by their answers;
  that was known from the control's 44 (above) and is now seen for the big model too.
- **The answers come soonest at effort low or high, alike: 34 to 36 s a task; medium is
  the slowest, 41 s.** The difference is one reply: medium counted the letters a second
  time in its visible answer (1,185 tokens, 57 s, against 421 and 618). High is not longer
  than low: 2,849 tokens against 2,983; the low line in the system message does not make
  this model think less. Five tasks cannot separate low from high.
- **The control gives the same answers in about half the wait: 19.5 s a task** (measured,
  llama.cpp's printout per prompt), against 34.4 at the big model's best. It writes as many
  tokens as the big model (2,957 against 2,849 to 3,826) at 31 tok/s against 15 to 23.
  So at equal seconds Rule 2 is lost on these tasks; at equal tokens it is a tie.
- A reply here is nearly all reasoning, and the answer comes only after it: its first
  piece arrives 0.3 to 1.2 s before the reply ends (7 to 8 s for the 25 sorted numbers,
  15 s for medium's count). The user waits for the whole reasoning in every case, even
  where the right answer stood in it far earlier (medium's sort at 15 of 42 s).
- Speeds of this run: replies at 15.2 to 22.8 tok/s, prompts of 40 to 200 tokens in 1.2 to
  4.4 s (23 to 52 tok/s: a short prompt does not fill a batch), the server up in 14.5 to
  16.9 s, 7 times. No reply looped at temperature 0, so no task needed the file's sampling.
- Tokens to the right answer are estimated (the "about" above): a stream's pieces are 4 to
  21% fewer than its tokens (the reader holds whitespace back to join it to what follows),
  so the count of pieces up to the answer is scaled by the reply's tokens over its pieces.
  The seconds are measured on the stream as it arrived. The control's are exact tokens, and
  its seconds to the right answer computed at 31.0 tok/s.

The answers are in `C/serve5-flash-exact.jsonl`: per request its pieces with their times,
its usage, finish_reason and the server's prompt and reply seconds;
`C/serve5-flash-exact.jsonl.server.log` and `.log` hold the server's and the jobs' lines.
**For never waiting, later, the same command with the server's flags at the end** and a new
OUT, e.g. `... C/serve5-flash-nowait.jsonl MFLASH WARMQ --ctx 32768 --no-wait 0`. Requests
now carry `keyhole_restart`, which never waiting puts RAM and VRAM back by before each one,
so that a reply does not depend on the requests before it in its job; the exact run above
was sent without it, which changes nothing in exact mode (`server.rs`: "Exact, the field does nothing").

## The same fifteen never waiting for the SSD

The same command, a new OUT and the mode's flag (main `a4817fe`, whose server takes it; the
loaded line ends "a reply never waits for the SSD but for a layer's 1 heaviest missing
experts"). Each request carries `keyhole_restart`: before it, the server puts RAM and VRAM
back to what the warm-up left (about 8,000 experts read back in 4.0 to 4.7 s, logged per
request), so that a reply does not depend on the requests before it. 4 rig jobs of about
130 s and a build: about 9 minutes of rig.

```
PY=python WHO=qwen-quality bash lab/serve-tasks.sh C/dev.json 0,2,3,4,5 low,medium,high C/serve5-flash-nowait.jsonl MFLASH WARMQ --ctx 32768 --no-wait 0
python -I lab/tasks.py chat-score C/dev.json C/serve5-flash-nowait.jsonl
python -I lab/tasks.py chat-same C/dev.json C/serve5-flash-exact.jsonl C/serve5-flash-nowait.jsonl
```

| 5 tasks | Solved | Wrong | Cut off | Malformed | Tokens to the end | Seconds a task | without the restore | exact, seconds a task |
|---|---|---|---|---|---|---|---|---|
| never waiting, low | 5 | 0 | 0 | 0 | 2,953 | 27.3 | **24.8** | 34.4 |
| never waiting, medium | 5 | 0 | 0 | 0 | 3,922 | 34.1 | 30.7 | 40.9 |
| never waiting, high | 5 | 0 | 0 | 0 | 2,955 | 28.8 | **25.3** | 35.5 |
| control (27B on llama.cpp), low | 5 | 0 | 0 | 0 | 2,957 | 19.5 | | |

| Tokens to the end, never waiting (exact) | mul | word | sort | count | dates |
|---|---|---|---|---|---|
| low | 614 (920) | 337 (337) | 558 (628) | 853 (421) | 591 (677) |
| medium | 840 (795) | 375 (375) | 662 (797) | 1300 (1185) | 745 (674) |
| high | 604 (591) | 374 (360) | 790 (577) | 439 (618) | 748 (703) |

- **The same answers as exact, all fifteen**, though 14 of the 15 replies are other texts
  (they part from exact's at character 15 to 528; only medium's word problem is the same
  reply to the letter). No task failed, so none was run again.
- **Seconds a task, what the mode is for: 25 to 31 s without the restore, against 34 to
  41 s exact, 25 to 29% less.** With the restore the yardstick adds (a user's chat has
  none), 27 to 34 s. Replies ran at 24.6 to 29.5 tok/s, against 15.2 to 22.8 exact; the
  replies are as long as exact's in all (2,953 to 3,922 tokens against 2,849 to 3,826), and
  prompts took the same 1.8 to 4.2 s.
- **Soonest again at low and high, alike** (24.8 and 25.3 s); medium is slowest (30.7), for
  the same reason as exact: it counted the letters again in its answer (1,300 tokens).
- **Against the control: still slower.** 25 s a task at best, against the control's 19.5 on
  the same five tasks with the same answers: the gap closes from about 15 s to about 5.
- One run is one sample: in this mode the expert that stands in for a missing one depends
  on when a read arrives, so a second run may write other replies.

The answers are in `C/serve5-flash-nowait.jsonl`, the server's lines (with each restore's
seconds) in `C/serve5-flash-nowait.jsonl.server.log`.

## The other way in: `engine answer`

From the prompt files above, through `lab/answer.sh` as for gpt-oss, once it runs this model:

  ```
  PY=python WHO=qwen-quality SECS=120 bash lab/answer.sh MFLASH WARMQ C/dev-low.bin C/dev-flash-flashtmpl-low-1500 1500
  python -I lab/tasks.py score C/dev.json C/vocab.json 1500 27b=FILES flash=C/dev-flash-flashtmpl-low-1500-0.bin,...
  ```

  What the engine lacks: `qwen4::command` has no `answer` (main.rs hands a qwen4exp file
  over before its own `answer`). Its body would work as it stands on `Qwen4`, which has
  `batch`, `step`, `rewind` (back to 0, which is what every prompt needs here) and
  `restart`; the end token is the file's `eos_token_id`, 248046 `<|im_end|>`, as `answer`
  already reads it. Prompts go one token at a time today (about 8 s a prompt at 15 tok/s),
  and at 17 tok/s a 1500-token reply is 88 s: a job of 170 s fits one or two tasks.
  (Not needed for the server route above, which now runs.)

## Not done

- No test set: neither test1 at 1500 nor a new one (decided so).
- The third development round (other families): withdrawn before it ran.
- The control at efforts other than low: medium on 3 tasks only, xhigh never.
- Repeatability: neither model's replies were made twice. llama.cpp's greedy replies are
  expected to repeat; the engine's exact replies may not to the token, because experts
  move into VRAM as each prompt passes, so what a request finds there depends on the
  requests before it in its job, and where the job boundaries fall depends on time.
- The client was not checked against llama-server's own `/v1/chat/completions` (no more
  llama.cpp runs); it was checked against a stand-in server in `tasks.py check`, and the
  prompts against llama.cpp's by `servecheck`.

## The judging on this format, by hand

All 28 replies read through the end of their reasoning:
- Every reply that ended by itself has exactly one `</think>`, then `\n\nAnswer: ...` and
  nothing else: no markdown, no restatement. No malformed reply.
- The four cut-offs stop inside the reasoning, with no `</think>`: scored as cut off, rightly.
- One right for a forgiven reason: reversing "vjgbsyoku", the 27B writes `ukoy sbgjv`,
  sees the space, says so six times ("I keep typing a space"), and answers with it. The
  letters are right; the rule added for gpt-oss (letters split by spaces are read across)
  counts it solved. It took 568 tokens for 9 letters.
- No answer came from the reasoning: the scorer reads only after `</think>`.
