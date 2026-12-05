# A release check of main 57da17f (2026-11-27)

**Status:** a release check of the engine as it stood on 2026-11-27 (main `57da17f`): the lab's scripted checks run once each in `qwen` and `qwen-lean`, compared with earlier records. It is a snapshot of that build, and its finding was that nothing was broken. Numbers of the day: [now.md](now.md).

Main's executable as it stood at 00:28
(`$MAIN/engine/target/release/keyhole-engine.exe`, nothing built; it holds 57da17f's server change, by its
strings). The lab's scripted checks, each run once, six rig jobs, the launchers' flags and effort medium.
Outputs in `results/cache/qwen-check/` (not shipped).

**In short: nothing is broken.** No refusal, no panic, no call the server mangled, no prompt read again, every
task solved at the first try in both modes. Every difference from the records below is explained by a change on
the list, by kernel work merged since the records' run, or by the PC at the time of a run. `qwen-lean` was 15%
faster than `qwen` in the session (35.5 tok/s for 30.9) and 11% faster a task, and its calls and answers were as
good.

## qwen

The session compared with `e2-session-today` and `today2` (`results/qwen-kernels.md`, "What a token that never
waits still waits for": the default rule, two runs on main of 2026-11-26 08:05, effort low, `KEYHOLE_TIMES=1`). The
tasks compared with `yard-t1` (`results/client.md`, "Sampling: the file's", 11:32, effort low, temperature 1).

| the session | records | this build |
|---|---|---|
| replies at their limit without a whole call | 1, 1: the third, an Edit cut at 384 | 1: the third, thinking closed at 192, then an Edit cut at 384 |
| malformed calls; calls the server mangled; prompts that left the context | 0; 0; 0 | 0; 0; 0 |
| thinking closed by the server | none (the cap of 1,024 lay past 384) | 2 of 8 (replies 3 and 6, at 192), each followed by a call |
| written, tok/s; one reply's | 1,218 at 29.7 and 1,053 at 29.3; 25.8 to 33.4 | 1,264 at 30.9; 26.3 to 39.4 |
| reading, s (request 1) | 42.8 and 42.8 (13.6, 14.4) | 51.2 (19.7) |
| experts in VRAM at load | 2,706 | 3,570, of which 576 are where the keys go |
| written picks of replies 1 to 7: VRAM, RAM, SSD; stood in for | 50.8, 48.8, 0.40%; 8.8% and 50.5, 49.1, 0.47%; 9.4% | 56.7, 43.0, 0.29%; 7.2% |
| GPU's clock, ms a token: up to the picks, shared and VRAM experts, idle until the CPU's sums, output: a token | 11.55, 2.45, 16.17, 1.25: 31.41 and 11.65, 2.45, 16.30, 1.25: 31.65 | 10.23, 2.60, 17.57, 1.24: 31.65 |
| CPU's clock: the experts that are there (us an expert), waiting for reads | 11.60 (44.7), 5.11 and 11.78 (45.1), 4.92 | 11.19 (47.7), 6.43 |
| outside the engine, ms a token | not printed then | 0.14 |
| the first request's prompt | 1,365 | 1,339 |
| RAM locked at load | yes | no |

| the five tasks | records | this build |
|---|---|---|
| solved; cut off; malformed | 5 of 5; 0; 0 | 5 of 5; 0; 0 |
| tokens written (up to the right answer) | 3,487 (1,860) | 3,841 (2,255) |
| thinking closed by the server | 1, at 1,024 | 3, at 750 |
| a task, without the restore | 21.2 s | 20.0 s |
| one reply's tok/s | 36.9 to 42.3 | 41.6 to 45.4 |
| experts in VRAM at load | 2,684 | 3,570 |
| picks from VRAM; stood in for | not printed | 68.2%; 3.2% |
| GPU's clock, as above | not printed | 9.65, 2.91, 8.59, 1.24: 22.38 |
| outside the engine (temperature 1) | not printed | 0.16 |

| the server's handling of calls and thinking | records | this build |
|---|---|---|
| `cases`: the cut-off reply sent back (request 2) | kept 1,221 of 1,243, all it held; 0.89 s | kept 1,221 of 1,243, all it held; 0.73 s |
| `cases`: the call sent back with its arguments reversed (request 4) | kept 1,336 of 1,367, all it held (a Bash call); 0.79 s | kept 1,373 of 1,404, all it held (an Edit of four arguments); 0.71 s |
| `think`: the order board | cap 1,024 at low: closed there, a Bash call listing the directory; 1,096 written in 31.4 s | cap 700, half of 1,400: closed there, a Bash call (`ls -la && node -v`); 760 written in 22.0 s |
| `think`: the snake game | at 1,024 not a pair (thought 1,400, 573 and 480 tokens) | thought 352, not closed, then a Bash call cut at 1,400 by `max_tokens` |

The `cases` records are `results/client.md`'s "A scripted session: the benchmark" (main's column), the `think`
records its "A cap on how long a reply thinks".

## qwen-lean

`KEYHOLE_IQ4=$MAIN/results/cache/qwen-lossy/iq4-finer KEYHOLE_KV16=1`. Compared with `e1-session-both` and
`f1-tasks-both` (`results/qwen-kernels.md`, "`KEYHOLE_IQ4`: the two projections in 4 bits"; 2026-11-26 17:04,
the old set `iq4`, every layer's copy, effort low).

| the session | records | this build |
|---|---|---|
| replies at their limit without a whole call | 1: the third, an Edit cut at 384 | 1: the third, thinking closed at 192, then an Edit cut at 384 |
| malformed calls; calls the server mangled; prompts that left the context | 0; 0; 0 | 0; 0; 0 |
| thinking closed by the server | none | 2 of 8 (replies 3 and 8, at 192), each followed by a call |
| written, tok/s; one reply's | 1,054 at 36.1; 32.4 to 43.6 | 1,379 at 35.5; 28.4 to 43.4 |
| reading, s (request 1) | 42.5 (15.3) | 44.6 (15.2) |
| experts in VRAM at load | 3,646 | 3,800, of which 288 are where the keys go |
| written picks of replies 1 to 7: VRAM, RAM, SSD; stood in for | not printed | 60.2, 39.6, 0.25%; 6.4% |
| GPU's clock, as above | 8.64, 2.71, 14.58, 1.24: 27.16 | 9.13, 2.70, 15.22, 1.24: 28.29 |
| CPU's clock, as above | 9.70 (45.1), 5.06 | 9.57 (44.3), 5.73 |
| outside the engine, ms a token | 0.12 | 0.12 |
| RAM locked at load | yes | yes |

| the five tasks | records | this build |
|---|---|---|
| solved; cut off; malformed | 5 of 5; 0; 0 | 5 of 5; 0; 0 |
| tokens written (up to the right answer) | 2,982 (1,921) | 3,590 (2,126) |
| thinking closed by the server | none | 3, at 750 |
| a task, without the restore | 16.4 s | 17.8 s |
| one reply's tok/s | 39.6 to 46.2 | 43.4 to 48.0 |
| experts in VRAM at load | 3,646 | 3,800 |
| picks from VRAM; stood in for | not printed | 69.8%; 2.9% |
| GPU's clock, as above | not printed | 8.63, 2.96, 8.20, 1.24: 21.03 |
| outside the engine (temperature 1) | not printed | 0.16 |
| RAM locked at load | yes | no |

## The differences, and what explains each

1. **Thinking closed by the server at 192 tokens in the session, 700 in `think`, 750 in the tasks**: the cap at
   half of a reply's room (57da17f), on purpose. Every close was followed at once by a well-formed call or by
   the answer. Medium's own cap of 2,048 was never reached: no request here had room for it.
2. **The third reply still ends inside an Edit at 384 tokens**, in both modes, as in every record: the script's
   limit. The Edit of `ask` is longer than what 192 tokens of thinking leave. No change caused it, and the cut
   call costs nothing: request 4 kept all the server held (4,654 of 4,686; lean 4,620 of 4,652).
3. **The first prompt is 1,339 tokens for 1,365**: effort medium. The template gives low a sentence ("Keep your
   thinking brief ...", `qwen.rs` `LOW`) and medium none.
4. **More experts in VRAM and more picks there** (qwen 2,706 to 3,570, VRAM's share 50.7 to 56.7%, stood in for
   9.1 to 7.2%; lean 3,646 to 3,800): the context's positions take VRAM only as it fills (9bb2a4a: 576 at load
   without a switch, 288 with KV16), with exact-size memory (09714bd, 122) and the indexer's ring (b726f12, 77)
   for qwen, whose record predates both. On purpose. Lean's set is the finer one, which saves 629 MB where the old
   one saved 944, so the switch adds fewer experts than it did. More picks from VRAM is also why the GPU's shared
   and VRAM experts take 2.60 ms where they took 2.45.
5. **The GPU's layers up to their picks**: qwen 11.6 to 10.23 ms. Kernel work merged after the records' run at
   08:18 on 2026-11-26 explains it: a step's products asking four steps ahead (1b4fc6f, 0.7 ms), the two
   write-backs asking for five elements (0499562, 0.4 ms), and the attention's scores in a kernel of their own
   (da947db, 0.14 to 0.22 ms), 1.2 to 1.3 ms by their own figures. None of the five changes on the list explains it. Lean 8.64 to 9.13:
   `iq4-finer` keeps the first 15 layers' `attn_qkv_gate` in Q8_0, on purpose (`results/qwen-lossy.md` has 8.43
   to 8.92 on the code reply).
6. **qwen's session read for 51.2 s where the records took 42.8, and its first two replies were slower** (26.3
   and 30.9 tok/s for 30.8 and 30.7). The PC at the time explains it, not the build. The load came right after
   another job and RAM was not locked ("room for 8642 in RAM (NOT locked)"). Through reply 2 the CPU's
   experts fit 74 to 79 us an expert, where the bus's floor is 44, and 47.7 by the end. The first batch's moves
   took 59.6 ms a layer where other runs took 14 to 20. In the same hour, lean's session and the qwen tasks
   loaded with RAM locked and read at the records' speed (request 1: 15.2 s for 15.3).
7. **Waiting for reads is 1.4 ms a token longer in qwen's session (6.43 for 4.9 to 5.1) and 0.7 in lean's (5.73
   for 5.06)**, with fewer picks from the SSD. No change on the list explains it. The drive's and the CPU's parts
   of a token move by 1 to 2 ms between runs (`results/README.md`), and qwen's run also had RAM unlocked. One run each
   does not settle it. The two builds in alternation in one job would.
8. **The tasks wrote more tokens** (qwen 3,841 for 3,487, lean 3,590 for 2,982): effort medium (no "keep it
   brief"), with three replies closed at 750. On purpose.
9. **The tasks' replies ran faster** (qwen 41.6 to 45.4 tok/s for 36.9 to 42.3, lean 43.4 to 48.0 for 39.6 to
   46.2). The sampler explains part of it: outside the engine takes 0.16 ms a token over 2,822 tokens drawn at
   temperature 1, where the old draw cost a thinking token 4.5 ms (`results/qwen-served.md`). The rest is, for
   qwen, the 886 more experts in VRAM. One run does not split the two.
10. **The session's tok/s**: qwen 30.9 for 29.3 to 29.7 (more experts in VRAM, less the slow first two replies;
    replies 3 to 8 alone 31.5 for 29.0 to 29.5); lean 35.5 for 36.1 (the finer set's 0.5 ms more on the GPU, and
    another text). The sampler plays no part: the session runs at temperature 0.
11. **The replies differ from the first request on** (medium's prompt), so the sessions wrote other tokens
    (1,264 and 1,379). After the cut edit, the model in both modes read again the lines it had been told were
    updated. That is the script's fixed results, as the records saw ("it read where it was handed 'updated'").
12. **RAM was not locked in 2 of the 6 loads** (qwen's session and lean's tasks), each one straight after another
    job. The same happened in 3 of 36 earlier session logs in `C/session`. The lock asks for 25 GB of
    working set, and the PC had 24.9 GB free afterwards. That is the PC, not the build: a risk for a user's
    start, which the status window names when it happens.

The self-checks need no rig, and all three pass: `python -I lab/session.py check` "self-check passed";
`python -I lab/tasks.py check` "self-check passed"; `node code-tools.mjs test` "ok". The server logs hold
numbers only: the tasks' logs, without `KEYHOLE_TEXT`, have no words of a prompt or a reply. No log has a
warning, an error or a refusal.

## The commands

`lab/session.py` takes `KEYHOLE_EFFORT` for every request it sends (unset: low, as before), and
`lab/serve-tasks.sh` takes `ENGINE` (unset: the repository's build). Both are this branch's. `--vision` is passed
as the launchers pass it when serving; no picture was sent.

```
M=C:/path/to/Keyhole; E=$M/engine/target/release/keyhole-engine.exe
V=$M/models/Qwen3.8-Flash-Next-GGUF/mmproj-Qwen3.8-Flash-Next-Q8_0.gguf
MFLASH=$M/models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf; WARMQ=$M/results/cache/qwen-engine/warm-wiki-1200.bin
LEAN="KEYHOLE_IQ4=$M/results/cache/qwen-lossy/iq4-finer KEYHOLE_KV16=1"          # for qwen-lean only
# the session, 8 requests (a1-session-qwen; with $LEAN: a2-session-lean): 110 to 115 s with the load
KEYHOLE_EFFORT=medium KEYHOLE_TURNS=1 KEYHOLE_TIMES=1 WHO=qwen-check bash lab/session.sh qwen session OUT $E --vision $V
# the five tasks (b1-tasks-qwen; with $LEAN: b2-tasks-lean): one job of some 150 s each
KEYHOLE_TEMPERATURE=1 KEYHOLE_TURNS=1 KEYHOLE_TIMES=1 PY=$M/.venv/Scripts/python WHO=qwen-check ENGINE=$E \
  bash lab/serve-tasks.sh $M/results/cache/tasks/qwen/dev.json 0,2,3,4,5 medium OUT.jsonl $MFLASH $WARMQ --ctx 32768 --ram-gb 24 --no-wait 0 --vision $V
python -I lab/tasks.py chat-score $M/results/cache/tasks/qwen/dev.json OUT.jsonl
# the cases and the thinking, qwen (c1-cases-qwen, c2-think-qwen)
KEYHOLE_EFFORT=medium KEYHOLE_TURNS=1 KEYHOLE_TIMES=1 WHO=qwen-check bash lab/session.sh qwen cases|think OUT $E --vision $V
```

## Not tested

- Claude Code itself: the API was spoken directly. Its replies of 8,192 tokens, where medium's cap of 2,048
  applies; a session past 5,600 tokens of context, a compaction, a context filled past five slots.
- A picture (`--vision` was given, no picture was sent); a document block, which is now a line of text; the
  write tool and the web tools beyond their self-test; the session at temperature 1 (`KEYHOLE_SAMPLE`).
- `qwen-exact`, the head, contexts other than 32,768, efforts other than medium.
- One run of each line. No control was run.
