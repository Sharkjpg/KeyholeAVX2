# Another program's GPU memory beside the engine, and how an engine ends

**Status:** What another program's use of the GPU's memory does to the engine, and how an engine is ended without a reset of the GPU (2026-11-27). Its outcome is in the launchers: they leave 1.2 GB of GPU memory for other programs, as [now.md](now.md) lists among the defaults, and ask an engine to stop before ending it. Since 2026-12-08 the load also makes the VRAM the driver took at a session's first requests, which had used up most of that spare (section 6). Numbers of the day: [now.md](now.md).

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

## 6. The VRAM a session takes after the load (2026-12-08)

The load sizes its experts so that `KEYHOLE_SPARE_GB` (1.2 GB in the app) stays free of the budget.
Then the engine's own VRAM grew over a session's first requests, with no buffer of its own made: in
a served session of Qwen4-35B-A3B's 4-bit-experts word as the app starts it (a context of 262,144 in
16-bit keys, 18 GB of RAM, the head and the vision part), by 622 MB, most of the spare. Two things
of the driver's took it, both kept once made: command memory for wgpu's command encoders, and the
room for the registers a kernel puts aside (its scratch). Both are smaller now, and the load makes
what is left before it sizes the experts: the session's growth is 43 MB.

The session is `lab/vramgrow.py`: the engine served, a read of 30,413 tokens of this repository's
documents, a reply of 1,500 tokens, a new short conversation, a read of 73,727 more; Windows'
counter of the process's dedicated GPU memory (`\GPU Process Memory(*)\Dedicated Usage`, MB) after
each. `KEYHOLE_VRAM_WATCH=MB` (new) makes the engine print every change of its VRAM use (the
driver's budget and use, `Gpu::vram`) of MB or more, with the place in the engine that was about to
submit work or had just submitted it.

```
bash "$MAIN/rig.sh" NAME 178 python -I lab/vramgrow.py TAG               # MORE="KEYHOLE_VRAM_WATCH=1", EXE=..., CHARS=12000 SECOND=0
engine/target/release/kbench.exe cmdkinds 200                            # what each kind of command takes, on encoders no other used
engine/target/release/kbench.exe cmdmem 800 2                            # what an encoder keeps, and for whom
engine/target/release/kbench.exe scratchring                             # the scratch's room made by a dispatch of no workgroups
KEYHOLE_KERNELS_DIR=DIR $E run ... ; engine/target/release/kbench.exe isascan DIR   # every kernel's registers and scratch
```

**Where it went.** With the watch, the build before (main, 13057a4): 136.1 MB inside the first
submission of the first read, and the rest in steps of about 2.4 MB while commands were being made,
over the first read's pieces (70 MB) and the first hundred passes of the first reply (370 MB), then
almost none.

- **The scratch.** Of the 182 kernels the load makes, one puts registers aside: the delta rule of a
  prompt's pieces (`k::delta_pieces`), 688 bytes a thread at 256 registers (`kbench isascan`, which
  compiles each kernel as the engine does and asks the driver, VK_AMD_shader_info). The driver makes
  one room for it on the GPU, sized for the kernel that asks most, at the first submission that runs
  it, and keeps it. A dispatch of no workgroups makes it too (`kbench scratchring`). `delta_pieces`
  holds two walks, one for runs of 8 positions or fewer and one by chunks of 8; the chunks' walk alone
  (`k::delta_chunks`) puts aside 192 bytes and `k::delta_runs` 64. Runs of more than 8 positions now
  take `delta_chunks` and runs of 5 to 8 `delta_runs`: every word of the output and the state as
  DELTA's (`kbench rewrites delta`, all 16 cases), and the first submission took 38.5 MB for 136.1
  (one job, the two builds in turn). `KEYHOLE_CHUNKS=0`: `delta_pieces`, as before.
- **The command memory.** The driver gives each of wgpu's command encoders memory of its own for the
  commands it records, in blocks of 2 MiB (some 32 of Vulkan's command buffers), and keeps what an
  encoder once took for whatever it records after. wgpu makes two of Vulkan's command buffers for a
  compute pass and one for the commands after it, and keeps every encoder it made for the next command
  buffers, the last one given back first. On encoders no other had used, 200 of each (`kbench
  cmdkinds`): a pass of one dispatch 141.6 KB, of twenty 158 KB; a pass followed by a copy, an event or
  a stamp 216 to 232 KB; a copy or an event set alone 10 to 11 KB. What an encoder keeps (`kbench
  cmdmem 800 2`): an encoder of 800 passes took 115.7 MB and one of 800 passes each followed by an
  event 170.4; made again, the first took nothing and the second 50.3 MB, being the first's encoder
  now; then 2 encoders of 400 alive at once took nothing more, 4 of 200 86.2 MB and 8 of 100 90.7. A
  run's commands made ahead hold its 40 layers in one encoder, some ten blocks, and every encoder that
  ever made one kept them, whatever it made after.

**What changed** (`engine/src/qwen4/encode.rs` `piece_layers`, `engine/src/qwen4/open.rs`
`made_ahead`, `engine/src/gpu.rs` `make_pools`):

1. A run's commands made ahead, and a step's chunks, go as command buffers of 3 layers each (2 with
   the cache warm-up), submitted together in order: a layer of a step makes 8 of Vulkan's command
   buffers, 11 with the warm-up, so a piece and the one wgpu adds at the submission fit a block.
   The same commands in the same order in the same submission. `KEYHOLE_PIECES=0`: one, as before.
2. `delta_chunks`, above.
3. The load, before it sizes the experts against the budget, dispatches every kernel it has jobs for
   with no workgroups (38.5 MB: the scratch's room), and makes 110 encoders' command memory, one
   block each, by encoders of one empty pass dropped unsubmitted (224.4 MB). `KEYHOLE_POOLS=N`.

The served session, the engine's VRAM by Windows' counter (MB), each build in its own job of one
sitting:

| build | experts in VRAM at the load | the load | the first read | the reply | a new conversation | the second read | grown |
|---|---|---|---|---|---|---|---|
| before (main) | 4,970 | 14,427 | 14,681 | 15,008 | 15,008 | 15,049 | +622 |
| 1 and 2, nothing made at the load | 4,969 | 14,425 | 14,540 | 14,634 | 14,634 | 14,662 | +237 |
| 1 to 3, 80 encoders made | 4,856 | 14,425 | 14,443 | 14,598 | 14,598 | 14,603 | +178 |
| 1 to 3, 110 encoders made (this build) | **4,821** | 14,427 | 14,444 | 14,465 | 14,465 | 14,470 | **+43** |
| this build, `KEYHOLE_SPARE_GB=0.62` | **5,149** | 15,008 | 15,026 | 15,047 | 15,047 | 15,051 | +43 |

The budget was 15,553 to 15,555 MB throughout (`Gpu::vram`). Before, the session ended with 0.5 GB of
it free where the load had left 1.2; now with 1.08. The last row ends the session where the build
before ended it, at 15,051 MB, with 5,149 experts in VRAM for 4,970: 179 more experts, 3.6%, in the
same VRAM once a session has begun. Which spare the app keeps is a choice this record does not make:
with 1.2, the load now holds 149 fewer experts than it said before, and the spare it promised holds.

The two shorter sessions in one job each (a read of 3,404 tokens and the reply), the builds in turn:
the build before grew by 246 MB over the read and 327 over the reply; with 1 and 2, by 109 and 100.
With 1 alone against nothing (`KEYHOLE_PIECES=0`), the reply grew by 99 MB for 352.

The 8-bit file at the same load (`--ctx 262144 --ram-gb 18`, its Q8_0 head): 2,394 experts in VRAM
for 2,472.

**The speed, like for like.** One kept text (the new build's run with `--save`), both executables
from one folder, in turn, one job each: `KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0
KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_KV16=1 KEYHOLE_WARM=share $E run
$MQ4E engine/fixtures/qwen4-35b-warm-wiki-1200.bin $C/qwen-keep/chat.bin --tokens 600 --ram-gb 16
--batch 1024 --head $HEAD4Q --temperature 1 --top-p 0.95 --top-k 20 --seed 1 --follow KEPT.bin`, with
`--ctx 65536 --vram-gb 7` (the same 3,955 experts in both) and with `--ctx 262144` (the app's load):

| build | experts in VRAM | read, tok/s | written, tok/s | VRAM's share of the written picks |
|---|---|---|---|---|
| before, `--vram-gb 7` | 3,955 | 1,002.17, 1,026.23 | 106.48, 109.43 | 86.6% |
| this build, `--vram-gb 7` | 3,955 | 990.73, 1,046.82 | 108.52, 109.03 | 86.6% |
| before, the app's load | 4,970 | 1,004.69, 1,013.89 | 111.72, 113.37 | 90.6% |
| this build, the app's load | 4,821 | 1,022.37, 993.65 | 114.47, 110.86 | 90.1% |

The pieces cost nothing that two runs of one build do not differ by more. At this prompt of 10,000
tokens the 149 experts fewer moved half a point of the written picks to RAM and no speed that shows.

**The gates**, this build: the unit tests (175 passed, 0 failed); Flash-Next's 46 tokens `--still`,
`--batch 2` to `8` and `46` (`f6619eb5c28cdb77`, all 2,208 picks, KL 1.3e-9), moving
(`17824bbef4fa73ec`), `--batch 46 --trades 0` (`af0aea7703ac6ea4`), the budget of 8 and `--batch 49`
(`0887f49479e0968f`, all 2,352 picks), going back (`2ccb92608d152a86`; `44fb1d4e934ae8fc` at
`--vram-gb 5` with and without the head); Qwen4-35B-A3B's 46 tokens `--still` and `--batch 46`
(`c01cb1a95f03ab1d`, all 1,840 picks), unsloth's Q4_K_M (`60a33d67c58763ac`); `kbench rewrites`
("the same bits"). The other unsloth files' gates were not run.

**Not checked.** The speed deep in a long context, where the 149 experts fewer of the default spare
would show most; pictures (the vision part makes its own work); Flash-Next's experts at its loads
(its gates hold, and the load makes the same 263 MB ahead); a session with more encoders alive at
once than this one (deeper contexts, the scratch's own work): the watch shows any growth that comes
back. The blocks' sizes are this driver's; another GPU or driver was not tried. That 110 encoders
is the least that holds the session: 80 left 178 MB to grow, 110 left 43, more was not tried.

## 7. The spare once the session no longer grows: 0.6 GB (2026-12-08)

With section 6's build, the VRAM a session takes after the load is made at the load, so the same spare holds fewer
experts at the load and keeps them all through the session; before it, a spare of 1.2 GB was some 0.6 GB once a
session's first reply was written. Each model's loads, the build before section 6 (`13057a4` with the app's changes
since, which touch no engine file) and the build after it, both run from one folder:

```
# Qwen4-35B-A3B, the 4-bit-experts file, the flags of results/qwen4-35b.md's head comparison, 8 tokens:
KEYHOLE_SPARE_GB=S KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_KV16=1 KEYHOLE_WARM=share \
  $E run $MQ4E $C/qwen4-35b/warm-wiki-1200.bin $C/qwen-keep/chat.bin --tokens 8 --ctx 262144 --ram-gb 18 --batch 1024 --head $HEAD4Q
# Flash-Next, exact with its head, the code reply's kept text (results/qwen.md):
KEYHOLE_SPARE_GB=S KEYHOLE_HEAD_LIST=65536 $E run $MFLASH $WARMQ $C/qwen-engine/code.bin --tokens 250 --ctx 32768 --ram-gb 24 \
  --no-wait 0 --head $HEAD --follow $C/qwen-engine/exact-code-250.bin
```

| build, spare | Qwen4-35B-A3B's experts in VRAM | Flash-Next's experts in VRAM | Flash-Next's code reply, written, tok/s |
|---|---|---|---|
| before, 1.2 GB | 4,970 | 2,356 | 64.10, 65.01, 64.24 |
| after, 1.2 GB | 4,821 | 2,261 | 63.08, 63.10 |
| after, 0.62 GB | 5,149 (section 6) | 2,471 | 65.83 |
| after, 0.6 GB | **5,161** | **2,478** | **65.00** |

At 1.2 GB, Flash-Next's code reply was written 2.1% slower than before, its VRAM holding 95 experts fewer, in two
rig jobs that ran the two builds in either order. At 0.6 GB, 1.5% faster than before (the mean of 65.00 and 65.83
against that of the three runs before), with 122 experts more; Qwen4-35B-A3B's load holds 191 more. Section 6's
session ended at the VRAM of the build before when its spare was 0.62. So the launchers and the app now leave 0.6 GB
(the app's setting goes by tenths); the app's "Room left on the GPU for other programs" keeps 1.2 for a program that
takes more, as a browser's video page did (section 2).

Not measured: a session's end at 0.6 GB (0.62 was the spare of section 6's served session), Flash-Next's growth
after its load (its load makes the same 263 MB ahead, and its gates hold), and the speed with a browser beside the
engine at the new spare.

## 8. What VRAM holds beside the experts and the keys at a full context's load (2026-12-08)

Deep in a long context the keys and values take the room of most of VRAM's experts, the CPU computes the rest at
RAM's rate, and a written pass waits some 3 ms for it; each expert's room that comes back (1.77 MB in the
4-bit-experts file) takes work off the CPU there. `KEYHOLE_VRAM_WATCH=1` now also prints, at the load, what VRAM holds
beside the experts and the context's keys and values, by part, as the load reckons it before it sizes the experts
(`layout.rs` `ledger`, whose sum is `beside`'s), and what was taken by then. Qwen4-35B-A3B's 4-bit-experts file as the
app loads it (the head's 4-bit copy, 16-bit keys, a context of 262,144, 18 GB of RAM, batches of 1,024, a spare of
0.6 GB), main `7d0d3e1`:

```
KEYHOLE_VRAM_WATCH=1 KEYHOLE_TIMES=1 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_KV16=1 \
  KEYHOLE_WARM=share KEYHOLE_SPARE_GB=0.6 $E run $MQ4E $C/qwen4-35b/warm-wiki-1200.bin $C/qwen-keep/chat.bin --tokens 8 \
  --ctx 262144 --ram-gb 18 --batch 1024 --head $HEAD4Q
```

| part (as reckoned) | MB |
|---|---|
| the file's tensors in VRAM (the output matrix's 540 among them) | 2,540.8 |
| the batch's rows for 1,024 positions, but the indexer's scores | 449.7 |
| the indexer's scores, a row of 65,536 blocks a position of the batch | 268.4 |
| the indexer's pooled keys (10 layers) | 335.5 |
| the indexer's raw keys, in rings | 5.3 |
| the recurrent state, in its copies | 526.9 |
| the rotary table | 67.1 |
| the other tables | 12.2 |
| the head's tensors (its experts, all in VRAM, and its output matrix) | 772.9 |
| the head's cache of keys and values, its raw keys and its rows | 704.7 |
| all of it, as reckoned | 5,683.6 |
| made at the load for what a session's first requests take (section 6) | 38.5 + 224.4 |
| taken from the load's start until the experts are sized (22.0 before it) | 5,764.5 |

The reckoning comes out some 180 MB high against what was taken (the router, held in bf16, counts as the file's f32).
The load held 5,286 experts; 3,020 of them stand where a full context's keys and values go, so 2,266 stay at a full
context.

**Built: the head's raw keys in a ring** (`keep.rs` `head_ring`; `KEYHOLE_HEAD_RING=0`: as before). The indexer's raw
key of a position is read once, when its block of four is pooled (`k::IDX_POOL`). The model's attention layers keep
them in a ring of a run's positions and a block more (`k::raw_ring`, 1,028 positions here); the head's layer filed
every position's, 512 bytes a position, 134 MB at 262,144. It keeps the same ring now, and a checkpoint carries the
four keys of the head's block as it carries the layers' (`Qwen4::carried`), so that going back finds them. The head
writes the same keys and pools the same blocks: every bit is the same.

Two jobs, the two settings in turn and in either order, 600 tokens following the kept chat text (section 6's
command, `--ctx 262144` and the spare of 0.6 GB):

| | experts in VRAM at the load | at a full context | written, tok/s |
|---|---|---|---|
| `KEYHOLE_HEAD_RING=0` (as before) | 5,286, 5,289, 5,286, 5,289 | 2,266, 2,269 | 160.12, 155.35, 149.86, 144.26 |
| the ring (this build) | **5,362**, 5,365, 5,362, 5,362 | **2,342**, 2,345 | 157.78, 150.02, 152.22, 151.95 |

76 experts more, 3.4% more at a full context; in each job every run was slower than the one before, whichever it
was, and the two settings' means are 152.4 and 153.0 tok/s.

**Not built, the next largest.** The indexer's scores take a row of a context's blocks for every position a batch's
piece holds (268 MB at 262,144 and pieces of 1,024, 151 experts' worth), for a choice each position makes alone
(`k::IDX_SCORES`, `k::IDX_SELECT`): run over the piece in chunks of, say, 64 positions, scores and choice in turn,
they would take 17 MB with every bit the same and some 16 dispatches more a layer of a piece. That needs the two
kernels to take a chunk's place and the piece's dispatch to go chunk by chunk. The batch's other rows (450 MB) serve
pieces of 1,024 and their speed; the command memory (224 MB) holds a session's growth (section 6); the output matrix
and the recurrent state's copies are other work's.

Not run: the gates and the unit tests on this build (going back with the head is the gate the ring touches); the
written speed deep in a long context, where the 76 experts would show most; Flash-Next, whose head files the same
134 MB at 262,144.
