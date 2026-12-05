# Another program's GPU memory beside the engine, and how an engine ends

**Status:** What another program's use of the GPU's memory does to the engine, and how an engine is ended without a reset of the GPU (2026-11-27). Its outcome is in the launchers: they leave 1.2 GB of GPU memory for other programs, as [now.md](now.md) lists among the defaults, and ask an engine to stop before ending it. Numbers of the day: [now.md](now.md).

2026-11-27. In a real session of Claude Code on the engine (the 8-bit file, a context of
131,072, 1,724 experts in VRAM), a browser was opened beside the engine. Windows wrote a live
kernel report of a GPU engine's timeout (code 141); then the engine's next reply had one tick
of 2.6 s, and the engine was stopped. This record says what another program's use of the GPU's
memory does to an engine, measured with a tool that takes memory in steps. It also says how an
engine is ended without a reset, and what the spare that the launchers now leave costs.

`MAIN`, `C`, `E`, `MFLASH` as in `results/README.md`, `MQ8` as in `results/qwen-q8.md`. Every run
is one rig job of `lab/vram.sh` (its header says the modes) or `lab/vram-edge.ps1`; logs are in
`$C/vram-yield/`. GB are 1e9 bytes throughout, as the engine's own lines have them.

## The findings

1. **Memory pressure stalls the engine; in these runs it reset nothing.** Another program's
   allocation lowers the engine's budget (VK_EXT_memory_budget) at once, by the amount taken.
   Nothing of the engine's moves, and its speed does not change, until the card is full. That came
   at 1.07 GB taken beside an engine that left 0.5 GB. From there Windows evicts the engine's
   memory and each token waits inside its submissions for it: 0.6 to 2.0 s a token. Given back,
   the engine is whole again in 2 s.
2. **A browser's first seconds with a video page took 1.2 GB.** A page of text took 0.13 to
   0.38 GB.
3. **An engine ended in the middle of its GPU work makes Windows reset the GPU's engine.** A
   writing engine ended by bash's `kill` did so 2 times in 4. Each of its submissions waits, at
   every layer, for an event the CPU sets. Asked first instead (the new `KEYHOLE_STOP`, which the
   scripts now use), 0 times in 10.
4. **The reset of the session is not explained.** By its log's own seconds the engine was idle
   between two requests then, with nothing of its own on the GPU. Three bursts of 1.2 GB in 4 s
   beside an idle engine reset nothing.
5. **The launchers now leave 1.2 GB** (`KEYHOLE_SPARE_GB`). That costs 254 experts of the 4-bit
   file in VRAM, and the speed written moved no more than runs of the same thing differ.

## The card, the budget, the counters

The card has 17.163 GB: Windows' `HardwareInformation.qwMemorySize` (17,163,091,968 bytes) and
the driver's largest device-local heap say the same. A process alone on it is given a budget of
16.313 GB. The desktop alone holds 0.6 to 0.8 GB. Windows' counters (`\GPU Adapter
Memory(*)\Dedicated Usage`, `\GPU Process Memory(*)\Dedicated Usage` and `Shared Usage`) are what
`vramtake` prints each second. `KEYHOLE_BUDGET=1` makes the engine print, once a second at the end
of a written token, its own budget, use and memory in RAM as the driver gives them, the tokens of
that second, the longest, and a token's parts. With `KEYHOLE_TIMES=1` it adds the GPU's clock,
working and idle.

`vramtake` (`engine/src/bin/vramtake.rs`) takes VRAM in buffers of `--step-mb` MiB every
`--every` s and writes each byte. Each second it clears 4 KB of every buffer, as a program that
draws uses its memory. It gives everything back when asked, or with `--halve` when the engine
slows by half or a token takes more than `--longest` s.

## 1. Memory taken beside a writing engine

```
VRAMTAKE="--halve --wait 8 --step-mb 128 --every 2 --max-gb 7" bash "$MAIN/rig.sh" NAME 170 bash lab/vram.sh press q8-a $MQ8 3000 165
VRAMTAKE="--halve --longest 0.5 --wait 8 --step-mb 128 --every 2 --max-gb 7" bash "$MAIN/rig.sh" NAME 170 bash lab/vram.sh press q4-a $MFLASH 5000 165 --no-wait 0
```

Both at a context of 131,072, the code prompt and then the reply, 0.134 GB taken every 2 s from
8 s on. The 8-bit file in exact mode: 1,695 experts in VRAM, 15.14 GB used of a budget of 15.56 to
15.59, the card at 15.79 before the first step. Its rows, seconds after the tool began:

| taken (GB) | card | engine, Windows' count | engine's budget | engine's use, the driver's | tok/s | longest token (s) | a token's GPU part (ms) | GPU's clock, working / idle (ms) |
|---|---|---|---|---|---|---|---|---|
| 0 (0 to 7 s) | 15.79 | 15.17 | 15.56 | 15.14 | 10.0 to 14.3 | 0.09 to 0.18 | 12 to 13 | 15 to 16 / 52 to 84 |
| 0.13 (9 s) | 15.93 | 15.17 | 15.43 | 15.14 | 8.6 | 0.19 | 13.0 | 15.7 / 100 |
| 0.54 (15 s) | 16.33 | 15.17 | 15.02 | 15.02 | 7.3 | 0.19 | 12.9 | 15.7 / 121 |
| 0.94 (20 s) | 16.73 | 15.17 | 14.76 | 14.76 | 10.4 | 0.17 | 12.8 | 16.1 / 79 |
| 1.07 (22 to 23 s) | 16.74, 16.82 | 15.04, 15.17 | 14.62, 14.49 | the same | 14.6, 8.1 | 0.11, 0.69 | 12.5, 57.0 | 16.0 / 51, 106 |
| 1.34 (26 to 29 s) | 16.82 | 14.90, 14.77 | 14.35, 14.22 | the same | 5.8, 4.9 | 0.64, 1.27 | 108, 129 | 16.9 / 156, 189 |
| 1.75 (32 to 34 s) | 16.82 | 14.50, 14.36 | 13.95 | the same | 0.7 | 1.41 | 1,335 | 17.4 / 1,393 |
| 2.01 (36 to 37 s) | 16.82 | 14.23 | 13.68, 13.55 | the same | 0.6 | 1.72 | 1,629 | 16.6 / 1,705 |
| 2.15, then given back (38 to 41 s) | 16.82, 14.67 | 14.10, 15.17 | 13.41, 15.56 | 13.41, 15.14 | 3.8 | 1.98 | 185 | 16.1 / 247 |
| 0, from 2 s after (42 to 54 s) | 15.74 | 15.17 | 15.56 | 15.14 | 4.3 to 8.8 | 0.15 to 0.30 | 12 | 14 to 16 / 104 to 220 |

The engine's shared memory by Windows' count stayed 0.69 GB throughout: its memory was evicted,
not moved where the GPU still reads it. The GPU's clock says the kernels were not slower (15 to
17 ms of work a token); the time was idle inside the engine's own submissions. The tool gave
back late in this run (at 39.8 s, on two lines under half the speed): exact mode's speed swings
with the SSD, so the next run gave back on the first token over 0.5 s instead.

The 4-bit file never waiting (3,263 experts in VRAM, 15.15 GB used of 15.56, 32 to 46 tok/s): the
same sequence at the same amounts. The budget reached the engine's use at 0.54 GB taken. The card
was full (16.69) and the engine's memory first moved (15.18 to 15.05) at 1.07 GB. Tokens were
unchanged up to there (36 to 40 tok/s). The first token over 0.5 s (0.62 s) came at 1.07 GB, and
everything was given back at once. The engine was whole 2 s later, after one token of 0.56 s.

So beside an engine that left 0.5 GB, the room another program has is the card's 1.37 GB free,
less about 0.35 GB that Windows keeps back. The budget is crossed 0.5 GB before that, and that
crossing is a signal the engine could act on: it falls at once and by what is taken.

## 2. What a browser takes

```
bash "$MAIN/rig.sh" NAME 120 pwsh -NoProfile -File lab/vram-edge.ps1 -Out $C/vram-yield/edge.log
```

Edge with a fresh profile, no engine running, the card at 0.81 GB before. A long page of text (an
encyclopedia's article on a country): its GPU process held 0.13 to 0.38 GB. Then a video page
beside it: 0.52, 0.96 and 1.20 GB in the first 4 s, settling at 0.50 GB; the card's use rose from
0.81 to 2.08 GB at the peak. Whether the video played was not seen (the counter of video decoding
named no instance). A browser of someone's own, with its tabs and extensions, takes at least that.

## 3. How an engine ends

Every layer of a written token is a submission that begins by waiting for an event the CPU sets
when that layer's CPU experts are done (`Gpu::wait_for_cpu`). A process ended between the two
leaves its GPU queue waiting on an event that no one will set. All the ways of ending an engine
ended it hard that way: `code.sh`'s `kill` (the app's Stop closes its input, then the app's
`kill -TERM` and, 20 s later, `taskkill /F`), `rig.sh`'s `timeout` at a job's limit, and Ctrl+C's
default in a terminal.

```
bash "$MAIN/rig.sh" NAME 170 bash lab/vram.sh ends ends-a 10 165 --ctx 4096 --vram-gb 2 --ram-gb 8          # bash's kill
ASK=1 STOP_AT=1 bash "$MAIN/rig.sh" NAME 170 bash lab/vram.sh ends ends-b 10 165 --ctx 4096 --vram-gb 2 --ram-gb 8   # asked first
```

The 4-bit file in exact mode on a 55-token prompt: the same per-layer submissions, and with 2 GB
of experts in VRAM the GPU waits on the CPU for more of each token. Each engine was ended 1.0 to
2.9 s into its writing, then the Application log was read for a new live kernel report.

| ended by | ends | new reports | gone after |
|---|---|---|---|
| bash's `kill` | 4 (stopped at the second report) | 2: `WATCHDOG-20261127-1745.dmp` and `-1746.dmp`, code 141, first reported 6.5 and 5.3 s after the kill | 3.2, 2.8, 0.8, 3.0 s |
| asked first (`KEYHOLE_STOP`), ended hard only if still there 3 s later | 10 | none | 0.56 to 0.87 s, every one by itself ("the engine stops as asked, in 5 to 11 ms: nothing of the GPU's was left waiting") |

The mend (`engine/src/gpu.rs`, `stop`): Gpu keeps every event it makes. A watcher takes a stop
asked by the file `KEYHOLE_STOP` names (made or touched after the process began), or by Ctrl+C,
Ctrl+Break or the console closing (the first one asks; a second Ctrl+C ends the process as
before). It then stops resetting events, sets every event until the device has nothing left to
run (2 s at most), and ends the process. A panic of the main thread releases the GPU the same way
before the process ends. `code.sh` and `rig.sh` ask first and end hard 3 s later; `rig.sh` still
says 124 at a job's limit, and a TERM to it asks its job the same way (143 in 0.5 s). `code.sh`
writes "the engine was stopped" only once the engine is gone: the engine writes the log at its own
place in it, and its stop's line wrote over a line appended beside it a moment before.

Through the app, on the real engine: `node chat/e2e-app.mjs` (a start, a reply, a restart into
another mode, a stop) passed in 77.4 s, and the Application log named the same 54 reports before
and after it. Asked during a load with `KEYHOLE_LEND=2048`, an engine stopped by itself 0.94 s
after a stop at 8.0 s, and 3.1 s after one at 2.1 s: the watcher starts with the device, after
RAM is locked, and takes a stop asked before then at once. No report came of either.

**The resets on this PC since 2026-11-24.** The burst of reports that Windows logged with the
session's reset is Windows Error Reporting sending its queue again: each new report comes with
the old ones, so a report is known by its first time. New reports of code 141, with what was
known of an engine in the minute before them:

| report | first reported | an engine in the minute before |
|---|---|---|
| 11-24 21:14 | 21:14:38 | a job of `lab/answer.sh` on gpt-oss-20b (`$C/tasks/reuse-20b-0.log`) had written its last line at 21:14:30; its jobs end themselves at their seconds |
| 11-25 02:00 | 02:00:26 | not known |
| 11-25 04:55 | 04:55:09 | not known |
| 11-25 05:29 | 05:30:02 | not known |
| 11-26 00:41 | 00:41:46 | a session's server log was last written the same second |
| 11-26 13:35 | 13:35:23 | a session's server log was last written 54 s later |
| 11-27 16:45 | 16:45:37 | the session above: idle between two requests (its first reply ended between 16:44:51 and 16:45:29, the next began at about 16:45:54); stopped at 16:46:38 |
| 11-27 17:27 | 17:27:44 | the 4-bit run of section 1, ended by bash's kill while writing at about 17:27:38 |
| 11-27 17:45, 17:46 | 17:45:08, 17:46:37 | the ends of the table above |

Reports of codes 1a8 and 1b8 came at 05:42 and 05:43 on 11-25, 1.5 minutes after a server run's
log was last written. Three reports were made by the runs of this record: 17:27 by the press run's
end, before the mend; 17:45 and 17:46 by the test of ends.

**An idle engine under the same pressure.**

```
bash "$MAIN/rig.sh" NAME 170 bash lab/vram.sh idle idle-a 3
```

The 8-bit server at 131,072 (1,742 experts in VRAM), one short reply, 3 s idle, then 1.208 GB
taken in 3.6 s, held 10 s, given back; three times, then the engine ended idle. No report. The
engine's memory by Windows' count fell from 15.165 to 14.896 GB each time, and its next reply came
as usual. The code agrees: a step's last CPU part sets the last event before the step reads its
logits back, so between requests nothing of the engine's is queued on the GPU. So the reset of
16:45 is not explained. The engine was idle; neither an end nor memory pressure on an idle engine
reproduced it. What timed out is in the report, which needs an administrator to read.

## 4. The spare: `KEYHOLE_SPARE_GB`

The VRAM the load leaves free beside the engine, in GB. Both model families read it. Unset it is
0.5, as before, and every gate is as it was. `chat.sh` and `code.sh` set 1.2 unless it is set;
the app has it as "Room left on the GPU for other programs". With 1.2 GB left, a browser's 1.2 GB
reaches about the budget's room (1.13 GB) and stays about 0.5 GB below the card's filling (1.77 GB).

```
bash "$MAIN/rig.sh" NAME 170 bash lab/vram.sh spares q4 $MFLASH "0.5 1.2 2.0" --no-wait 0
CTX=131072 bash "$MAIN/rig.sh" NAME 170 bash lab/vram.sh spares q4-131k $MFLASH "0.5 1.2" --no-wait 0
bash "$MAIN/rig.sh" NAME 170 bash lab/vram.sh spares q8 $MQ8 "0.5 1.2"
```

The speed run of record (the 1,354-token code prompt, then 100 tokens), one run each:

| file, mode, context | spare (GB) | experts in VRAM | prompt (tok/s) | written (tok/s) |
|---|---|---|---|---|
| 4-bit, never waiting, 32,768 | 0.5 | 3,379 | 135.6 | 44.2 |
| | 1.2 | 3,125 | 122.8 | 42.6 |
| | 2.0 | 2,836 | 125.9 | 41.3 |
| 4-bit, never waiting, 131,072 | 0.5 | 3,267 | 124.5 | 39.8 |
| | 1.2 | 3,014 | 135.3 | 43.2 |
| 8-bit, exact, 32,768 | 0.5 | 1,757 | 75.4 | 11.00 |
| | 1.2 | 1,623 | 76.4 | 11.02 |

Each 0.1 GB is 36 experts of the 4-bit file, 19 of the 8-bit one. The speeds moved both ways by
less than two runs of the same thing differ, so their cost is not shown at this many runs.

## 5. What is not done

- **Giving VRAM back while the engine runs** is the next step, and is built only if resets or
  stalls are still seen with the spare. The bar is that no submission of the engine's idles more
  than about 0.5 s because another program took memory. The design: at the load, the VRAM experts
  of whole layers (7 layers is about 1.3 GB) go in buffers of their own, one a layer, so no kernel
  changes. A thread reads the budget every 100 ms. When it is under the engine's use plus
  0.25 GB, the engine gives back as many of those layers as it must at its next token, its next
  layer of a prompt's piece, or its next tick while idle: their slots empty, their jobs point at a
  stand-in, the buffer is destroyed. It takes them back from RAM once 0.5 GB more than a layer's
  buffer has been free for 10 s. Its price when nothing presses: no compute, nothing at a context
  of 32,768, and at 131,072 the key room the moved layers leave empty in their shared buffers:
  about 16 experts a layer of the 8-bit file and 28 of the 4-bit one, about what the spare costs.
  About 300 lines in the load, the moves and the server.
- The time Windows takes to lower a budget after another program allocates was read only once a
  second (it had fallen by the next second).
- Ctrl+C in a terminal was not run here (the console's handler is the stop's other way in); the
  forced ends and the app's checks used the file the scripts make.
- No control was run.
