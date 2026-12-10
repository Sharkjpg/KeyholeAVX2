# Host time behind a written token on an RX 9070 XT and a Ryzen 9 5900X

**Status:** measured on 2026-12-09 and 2026-12-10, one rig job at a time, on a PC other than
`rig.json`'s (below). Where a written token's CPU time went there, four changes that move the
commands behind a pass's layers off the main thread's critical path without changing a command, one
switch, off by default, that pins the CPU's pool a worker a core, and a check that the head's
settings stay. The model gates' check files were not on this PC, so those gates were not run (below,
"The checks run").

| Part | This PC | `rig.json`'s |
|---|---|---|
| GPU | AMD Radeon RX 9070 XT, 16 GB, RDNA4 (gfx1201), Vulkan through wgpu 24 | RX 7900 GRE, RDNA3 |
| CPU | Ryzen 9 5900X, 12 cores, 24 threads, Zen 3: AVX2, FMA, F16C, no AVX-512 | Ryzen 7 7800X3D, AVX-512 |
| RAM | 32 GB of DDR4 | 32 GB of DDR5-6000 |
| Drive | the model files on G:, read at 3.37 GB/s at the load (the engine's own line) | 5 to 6.6 GB/s |

Variables as in [README.md](README.md), and:

```
MUX=$MAIN/models/Qwen4-35B-A3B-UD-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
HEAD4Q=$MAIN/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf
F=engine/fixtures
K=engine/target/release/kbench.exe
# The qwen4-35b-iq4xs word as chat.sh runs it, with KEYHOLE_TIMES:
W="KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0
   KEYHOLE_WARM=share KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1"
env $W $E run $MUX $F/qwen4-35b-warm-wiki-1200.bin PROMPT --tokens N --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8
```

`PROMPT` is the code prompt (`$F/qwen-code-prompt.bin`, 1,354 tokens) or, for reads, the first 64,000
bytes of `docs/architecture.md`, `engine/src/qwen4/step.rs` and `docs/negative-results.md` as they were
at `f5f837d`, put together in that order (17,814 tokens, made with `$E tokens $MUX @TEXT OUT.bin`).

A run of several values "in turn" is the command above once for each value in one rig job, the
value set in the environment (`-`: not set); the text a run wrote is compared by the md5 of its
`written: [...]` line, `6c27cc72e1f3` for the code prompt's 600 tokens in every run of this record.

## Where a written token's time goes

The code reply, 600 tokens, at `f5f837d` (4,578 experts in VRAM: the driver gave the engine a budget of
13.14 GB, for 15.46 to 15.86 on `rig.json`'s PC; other programs held some 3.7 GB of the card, the
largest a desktop wallpaper's 1.08 GB and the window manager's 1.08 GB): written **106.90 tok/s**, the
prompt read at 586.11. On the GPU's clock, ms a token: the layers up to their picks 2.23, their
shared and VRAM experts 1.19, idle until the CPU's sums 2.34, the output 0.38. The CPU's experts:
52 us a call and 68.3 us an expert in that job, 41 to 50 and 53 to 64 in later ones (`rig.json`'s PC: 25
and 27.5, `results/qwen4-35b.md`).

The report's line for a run's end said where a pass lost most: the logits were in RAM 1.19 ms after
the CPU's last sum, and the CPU began to wait for them 3.53 ms after it (runs of one position made
ahead; 3.55 for runs of two, 3.82 of three); on `rig.json`'s PC the CPU had them at 1.26 to 1.38
(`results/qwen4-35b.md`, "A checking run's commands made ahead"). Timed with marks that were not kept,
ms a pass, means over the 265 passes of one run:

| between the run's last CPU part and the wait for the logits | us |
|---|---|
| `guess_found`: its kernel encoded | 263 |
| `guess_found`: its submission | 1,243 |
| the same submission after an explicit `device.poll(Maintain::Poll)` just before it | 443, the poll 955 |
| `head_run` (the head's catch-up): encoding 171, submission 226, the rest | 538 in all |
| `guess_step`: the first step's commands | 240 |
| `guess_step`: the chain's 13 command buffers encoded (`Chain::encode`) | 705 |
| `guess_step`: its submission | 195 |

wgpu 24 lets go of a submission's command buffers at the first submission or poll that finds it done
(wgpu-core's `Queue::submit` ends with `Device::maintain`): for a run made ahead, all 40 layers in one
submission, that was `guess_found`'s submission, 0.95 ms of this CPU. And `chain_ahead`, which makes
the chain's command buffers while the CPU waits for the logits, made none here: the logits were
already there.

## Two changes, the same commands

- **The run made ahead in two submissions** (`KEYHOLE_REAP`, 8 by default; 0 as before):
  its layers before the last 8 in a submission of their own, which the thread that makes the next
  runs' commands polls every 20 us, once it has made them, until wgpu has let go of it.
- **The head's chain made by that thread** (`KEYHOLE_CHAIN_AHEAD`; 0 as before): it is idle
  once it has made the next runs' commands, and now makes the chain's as far as a chain may go.

The code reply, 600 tokens, by the command above at `f5f837d` with the two changes, the switches set
in turn in one rig job (eight runs, the mode names which switches were on):

| mode | written, tok/s | the CPU waits for the logits from, ms after its last sum (runs of 1, 2, 3) |
|---|---|---|
| both off | 111.44, 114.26, 115.29 | 3.43, 3.29, 3.28 (first of each) |
| both on (the default) | **118.67, 119.10, 118.12** | 2.01 to 2.08 |
| `KEYHOLE_CHAIN_AHEAD` alone | 120.01 | 2.39 |
| `KEYHOLE_REAP` alone | 117.02 | 2.89 |

+4.3% on the means (113.66 to 118.63). In an earlier job with the reap alone against neither: 115.90,
116.25, 117.69 for 115.26, 115.99, 116.14, 115.73, inside the spread.

**The bits.** Neither change makes, drops or reorders a command: the same command buffers reach the
same queue in the same order, the reap only puts a submission's boundary between two of them, and the
chain's command buffers are made alike for every chain (`draft.rs`, `Chain::ahead`). The eight runs
above wrote the same 600 tokens (the `written:` line's md5 `6c27cc72e1f3` in each). No gate was run
(the lab's check files are not on this PC).

**On `1b9f48f`** (the two changes on it, which brought `KEYHOLE_KVRAM`), the same command, the
modes in turn in one job: both off 134.99 and 137.50 tok/s, both on 132.67 and 142.81 (a CPU-expert time
of 63.5 us in the 132.67 run, for 49 to 50 in the others), the same 600 tokens as above in all four
(md5 `6c27cc72e1f3`); the CPU began to wait for the logits 1.55 to 1.75 ms after its last sum for 2.61 to
2.74. VRAM held 5,384 experts in that job (other programs held less of the card than earlier).

## The commands behind a run's last layer in one submission

After a pass's last layer the CPU had 1.18 to 2.28 ms of its own (median, runs of 2 to 4
positions) before it waited for the logits, which by then were mostly in RAM ("from the layers'
end to the wait for the logits" 1.28 to 2.68 ms, "until the logits are in RAM" 0.01 to 0.22):
`guess_found` 474 to 998 us, `head_run`'s catch-up 153 to 266, `guess_step` 312 to 1014. Timed
inside (a build with eprintln, not kept), `guess_found`'s 474 were 446 us of `queue.submit` for one
small command buffer and 134 of encoding it. Submitting the three as one (`one_submit`), the first
submission after the run still costs some 320 to 350 us (wgpu lets go of the run's done
submissions there), so only part comes back. The same command buffers in the same order; `head_run`'s writes to the queue now go before the
best's kernels, which read none of what they write. `KEYHOLE_ONE_SUBMIT` in turn `- 0 - 0 - 0`,
KEYHOLE_SPARE_GB=0.6, the text the same in all six:

| | written tok/s |
|---|---|
| one submission | 150.46, 154.34, 153.41 |
| three (as before) | 146.59, 150.76, 153.55 |

Some 1.6%. What is left after the last layer is encoding, which grows with the positions:
`head_run` 150 to 300 us of encoding and 80 to 240 of decoding the tokens' rows and writing them,
a few dispatches taking as long as they do because the CPU pool's three lookers spin for 1 ms after
each call (cpu.rs `LOOKERS`), into this time.

## Those commands made during the run

The thread that makes the next runs' commands while the CPU computes a run's layers now first
makes this run's commands behind its last layer (`behind_ahead`, draft.rs `Behind`):
`guess_found`'s best, `head_run`'s catch-up and `guess_step`'s first command buffer, each keyed by
the call it is for and encoded by the same functions as before (`best_commands`, `catch_up`,
`guess_first`). In one traced run (eprintln, not kept) the three were taken in 219 of 267 passes;
the rest, runs made without that thread, encode them as before. `KEYHOLE_BEHIND_AHEAD` in turn
`- 0 - 0 - 0 - 0`, KEYHOLE_SPARE_GB=0.6, the text the same in all eight; "from the layers' end to the
wait for the logits", ms, for passes that check 1, 2, 3 and 4 positions:

| | written tok/s | layers' end to the wait |
|---|---|---|
| made during the run | 150.19, 153.96, 155.20, 153.72 | 0.95-1.03, 1.01-1.08, 1.16-1.28, 2.41-2.67 |
| as before | 152.13, 152.26, 153.93, 154.52 | 1.20-1.24, 1.34-1.37, 1.49-1.52, 2.48-2.55 |

So the CPU waits 0.2 to 0.3 ms sooner after a pass's layers, but the speed did not move in this
job (153.27 against 153.21). In an earlier job with the first two of the three made (6 runs) it was
154.78 against 151.81. What the CPU saves after the last layer the GPU's output mostly spends: by
then the CPU waits for it.

## The CPU pool a core each, pinned, every worker looking

The pool here was 19 workers on 24 hardware threads (`cpu.rs`: all but FREE and the caller's),
three of them looking for a call for 1 ms after each, the rest asleep until `run` wakes them: a
call cost some 40 us beside its experts, for 25 on the RX 7900 GRE's PC. The shapes, set by
switches built for this sweep and taken out (workers, lookers, the look's time, pinning), each shape
twice in mirrored order in one rig job, KEYHOLE_SPARE_GB=0.6, the code prompt and 600 tokens, the
text the same in all ten:

| pool | written tok/s | us a call | us an expert |
|---|---|---|---|
| as before: 19 workers, 3 looking | 154.67, 155.37 | 40, 41 | 47.5, 47.3 |
| 11 workers pinned a core each, all looking | 160.52, 162.58 | 16, 16 | 46.6, 46.9 |
| 11 pinned, 3 looking | 160.51, 160.98 | 23, 24 | 46.9, 46.3 |
| 11 not pinned, 3 looking | 153.06, 153.44 | 36, 33 | 54.2, 55.5 |
| 19, none looking | 153.25, 150.01 | 48, 49 | 47.9, 48.4 |

Pinned means worker i on logical processor 2(i + 1), a core's first thread, the first core left to
the caller. The pinning does it, not the count: eleven not pinned are no better than nineteen.
`KEYHOLE_POOL_PIN=1` alone now gives the second row's pool (a worker a core but one, all looking).
Against the default, `KEYHOLE_POOL_PIN` in turn `1 - 1 - 1 -`, the text the same in all six:

| | written tok/s | read tok/s (code prompt) | us a call |
|---|---|---|---|
| KEYHOLE_POOL_PIN=1 | 162.38, 163.63, 163.14 | 722.96, 724.14, 723.75 | 14, 16, 16 |
| as before | 154.54, 152.58, 153.82 | 701.95, 693.51, 733.35 | 39, 44, 42 |

and the 17,814-token read (`1 - 1 -`, 2 tokens written) at 874.07 and 887.14 tok/s for 848.53 and 836.11,
22 to 26 us a call for 48 to 51, the same text. So 6.1% more written and 4.5% more read here. It is
not the default: on the RX 7900 GRE's PC (8 cores, where it leaves 7 workers for 11) it wrote no
faster (below, "On the reference PC"), and it is not measured on a CPU without two threads a core.

## The head's drafts with the pool pinned: the settings stay

With `KEYHOLE_POOL_PIN=1` and KEYHOLE_SPARE_GB=0.6, the code prompt and 600 tokens, each value twice
in mirrored order in one rig job, the text the same in all runs:

| KEYHOLE_SURE | passes | tokens a pass | drafts made, kept | written tok/s |
|---|---|---|---|---|
| 0.3 | 252 | 2.38 | 525, 348 (66%) | 158.49, 153.48 |
| 0.4 | 263 | 2.28 | 463, 337 (73%) | 161.03, 151.80 |
| 0.5 (the word's) | 267 | 2.25 | 421, 333 (79%) | 163.32, 154.86 |
| 0.6 | 278 | 2.16 | 383, 322 (84%) | 161.25, 153.87 |
| 0.7 | 285 | 2.11 | 358, 315 (88%) | 159.90, 157.42 |

The job slowed some 6 tok/s from its first half to its second, so the pairs are what to compare:
0.5 is the best or within a run's noise of it. `KEYHOLE_DEEP` from 0.7 to 0.95 left the drafts at
267 passes and 333 kept (421 to 427 made): it acts from the fourth draft on, which a pass of 2.25
tokens seldom reaches; its tok/s (one run at 131.73, read 361.86, disturbed) say nothing more.
`--draft` 6, 8 and 10 gave the same passes and drafts and 162.40 to 162.81 tok/s. So the word's
SURE 0.5, DEEP 0.9 and draft 8 stay.

## The checks run

Driver: the records above were measured on driver 32.0.31044.16. The AMD installer moved this PC to
32.0.32029.2010 on 2026-12-10 (its Vulkan component then had to be installed on its device by hand:
`pnputil /add-driver amdvlk.inf /install`); the checks below are on 32.0.32029.2010, each build of
upstream `7b196ae` and of this change copied into its own worktree and built there.

**The tests.** `cargo build --release --offline` and `cargo test --release --offline --no-fail-fast`
(manifest `engine/Cargo.toml`) on 32.0.32029.2010: upstream 173 passed, 7 failed (the three K-quant
tests whose harness asserts AVX-512, and `top10_is_the_cpus`, `products_give_each_position_the_same`,
`experts_for_a_run_alone_and_by_expert`, `dense_products_of_a_step_and_of_a_batch`: on this driver
`the_kernel_lays_out_what_split_does` passes); this change the same 173 and 7; with the RDNA4 loops pull request merged, 180 passed, 3 failed. No new warning from the build. `node
docs/check-links.mjs`: 0 broken.

**The bits.** The code prompt, 64 tokens, the experts held still (`--vram-gb 9 --still`) and pieces
of 256 (`--batch 256`, so that no piece goes through the scratch, whose sums follow what RAM holds),
with `KEYHOLE_TRACE`, the rest as the command above, KEYHOLE_SPARE_GB=0.6:

| build | trace (md5 of the file, 1,662 lines) | text |
|---|---|---|
| upstream `7b196ae`, twice | `f162ca605e47e12d`, `f162ca605e47e12d` | `9a43fe91f91d` |
| this change | `f162ca605e47e12d` | `9a43fe91f91d` |
| this change, `KEYHOLE_POOL_PIN=1` | `f162ca605e47e12d` | `9a43fe91f91d` |
| this change, `KEYHOLE_REAP=0 KEYHOLE_CHAIN_AHEAD=0 KEYHOLE_ONE_SUBMIT=0 KEYHOLE_BEHIND_AHEAD=0` | `f162ca605e47e12d` | `9a43fe91f91d` |
| this change with the RDNA4 loops pull request merged | `f162ca605e47e12d` | `9a43fe91f91d` |

(Without `--batch 256`, upstream's own two runs part at the prompt's tenth layer-row: the scratch.)

**The speed.** The code prompt, 600 tokens, by the command above with KEYHOLE_SPARE_GB=0.6, in one
rig job in this order (the text `6c27cc72e1f3` in all fourteen):

| round | upstream | + loops PR | + host-time PR | host-time PR, `KEYHOLE_POOL_PIN=1` | both PRs |
|---|---|---|---|---|---|
| 1 (this order) | 140.95 | 148.37 | 145.02 | 143.70 | 145.54 |
| 2 (the reverse) | 140.00 | 146.13 | 145.26 | 148.49 | — |
| 3 (as 1) | 142.09 | 139.38 | 158.95 | 164.21 | 163.39 |

tok/s written. The job sped up some 15 tok/s within its third round, between the loops PR's run and
the host-time PR's (the CPU's experts, 24 to 40 us a call, moved with it), so the rounds are what to
compare, not the means. Every run of the host-time PR wrote faster than every run of upstream. From
the layers' end to the wait for the logits, passes of one position: upstream 2.19, 2.27, 2.25 ms;
the host-time PR 0.94, 1.02, 0.98; with `KEYHOLE_POOL_PIN=1` 0.95, 0.96, 0.81, and the pool's call
17 to 19 us for 29 to 31.

**Not checked:** the model gates (their check files were not on this PC; run since on the
reference PC, below); a CPU without two threads a core, for `KEYHOLE_POOL_PIN` (it pins worker i to
logical processor 2(i + 1), which assumes Windows' numbering of a core's two threads); Flash-Next
on this PC; a served session.

## On the reference PC

`rig.json`'s PC (RX 7900 GRE, Adrenalin 26.11.2; Ryzen 7 7800X3D, AVX-512), on 2026-12-10: this
change and the RDNA4 loops change ([rx9070xt.md](rx9070xt.md)) applied together on that day's main,
against main built the same hour, one rig job at a time. Main had the head's `engine dump` by then,
whose copy of the run's residuals `catch_up` now makes; a catch-up made during the run is not taken
while a dump runs. Variables as in [README.md](README.md) and above, with `HEAD4` the head's 8-bit
file (`$MAIN/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q8_0.gguf`) and `MQ4E` the 4-bit-experts file
(`$MAIN/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002.gguf`).

**The tests and the gates.** `cargo test --release --offline --no-fail-fast`: 183 passed, 0 failed
(main's 180 and `unroll.rs`'s three). No run printed the unroll probe's line: it finds this card's
driver right, so the kernels compiled are main's. Each gate gave main's hashes with either engine:

```
$E verify $MUX $C4/warm-wiki-300.bin $CQ/iq4xs/model-check-prose.bin --vram-gb 9 --still --batch 46   # ccedd55e2892fec9
$E verify $MQ4E $C4/warm-wiki-300.bin $C4/iq4/model-check-prose.bin --vram-gb 9 --still              # 7b1ae35bde8da98a
$E verify $MQ4 $C4/warm-wiki-300.bin $C4/model-check-prose.bin --vram-gb 9 --still --batch 46         # c01cb1a95f03ab1d
$E back $MUX $C4/warm-wiki-300.bin $F/qwen-ref-code-tokens.bin --vram-gb 9 --still --batch 4 --tokens 8 --at 40 --head $HEAD4Q
    # 9 of 9 rows, 2e3cf5d115934423 and d7afd732ecd24384
KEYHOLE_KVRAM=1 KEYHOLE_KVRAM_SLOTS=4 $E back $MQ4 $C4/warm-wiki-300.bin $F/qwen-ref-code-tokens.bin --vram-gb 9 --still \
    --batch 4 --tokens 8 --at 40 --top-k 8 --head $HEAD4    # 9 of 9 rows, 9aef1ff30e0ac980 and c9b9c854a56c2fa1
engine/target/release/kbench.exe rewrites                  # ends with "the same bits"
```

**The bits of a pass with drafts.** As "The bits" above (the code prompt, 64 tokens, `--vram-gb 9
--still --batch 256`, `KEYHOLE_TRACE`), with the word's settings. UD-IQ4_XS: the trace `cbf93aa453454d4b`
(1,326 lines) and the text `9a43fe91f91d` for main, this change, its four switches set to 0, and
`KEYHOLE_POOL_PIN=1`; the text is the one the RX 9070 XT wrote. Flash-Next with its head, exact
(`$MFLASH`, `--ram-gb 24 --no-wait 0 --ctx 4096`): `f6712f8bbbf87656` (1,382 lines) and the text
`15ee9a67a23e` for main and this change. At `--ctx 32768` the head and the context's keys left room
for only 2,737 to 2,739 of the 3,255 experts `--vram-gb 9` asks for, and the engine says such runs do
not give the same bits: there the two traces parted at the prompt's layer 38, with the same text.

**The speed.** UD-IQ4_XS as the app starts it, the code prompt and 1,000 tokens, each in turn in one
rig job in mirrored order:

```
env KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=0.6 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 \
    KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share \
    $E run $MUX $C4/warm-wiki-1200.bin $F/qwen-code-prompt.bin --tokens 1000 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8
# drawn: the same with --temperature 1 --top-p 0.95 --top-k 20 --seed 1
```

| written tok/s | the most likely token | drawn |
|---|---|---|
| main | 217.60, 217.15 | 205.61, 205.47 |
| this change | 219.19, 219.13 | 205.76, 206.50 |
| this change, its four switches set to 0 | 217.50, 217.74 | not run |
| this change, `KEYHOLE_POOL_PIN=1` | 218.27, 218.87 | not run |

The text was the same within each column (`0b1f4464641c` in 300 passes, `13c755798b28` in 357), and
the prompt was read at 987 to 997 tok/s in every run. So 0.8% more written on the most likely token
and 0.3% drawn: less than on the Ryzen 9 5900X, because this CPU spent less on those commands to
begin with. From the layers' end to the wait for the logits, passes that checked 1 to 3 positions
(the runs made ahead) took 1.12 to 1.38 ms on main and 0.47 to 0.55 with this change; passes of 4 to
8 positions, which are not made ahead, took 0.54 to 0.83 on both, and half of all passes checked 4.
The pinned pool, 7 workers for 11, wrote no faster than this change without it, so it stays off.

Flash-Next, exact with its head, following the code reply's kept 250 tokens (`results/qwen.md`), the
app's spare of 1.2 GB, in turn main, this change, this change, main:

```
KEYHOLE_HEAD_LIST=65536 KEYHOLE_SPARE_GB=1.2 $E run $MFLASH $C/qwen-engine/warm-wiki-1200.bin $C/qwen-engine/code.bin \
    --tokens 250 --ctx 32768 --ram-gb 24 --no-wait 0 --head $HEAD --follow $C/qwen-engine/exact-code-250.bin
```

62.06 and 62.61 tok/s on main, 62.09 and 63.02 with this change: the same within the runs' spread
(77 or 79 passes in both builds, as the experts in VRAM fell: 2,144 or 2,145).

**Not checked here:** Flash-Next's own gates (`verify` with and without `--still`, the sparse
attention's, going back with the head) with this change, beyond the trace above; a served session.
