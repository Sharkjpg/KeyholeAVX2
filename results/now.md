# Where things stand

The current numbers in one place, each with where it was measured. The records around this page
say how each came to be; when a newer measurement replaces one here, this page changes with it.
Last brought up to date: on 2026-12-09, Qwen4-35B-A3B's numbers of the 0.1.5 release (below, "0.1.5"); on 2026-12-08, its reading and writing after the fifth round and its new
drafting head, measured on `da90ee6` (below, "After the fifth round"); on 2026-12-07, its reading and writing on
`2442db6` ("Reading and writing after the fourth round"); the rest of its section and the defaults on
2026-12-05, from the records and nothing re-measured; the Qwen3.8-Flash-Next sections were not re-checked:
their sessions are of 2026-12-04, the code reply with the head and the moves of 2026-12-02 and 2026-12-04
(the ninth and tenth kernel passes), the rest of 2026-11-30, `main` at `9890c66`. The engine runs two
families: Qwen4-35B-A3B and Qwen3.8-Flash-Next. The records of the models it no longer runs
(gpt-oss, Ornith-1.5, Qwen3.8-27B) are in [archive/](archive/README.md).

The reference PC: AMD Radeon RX 7900 GRE (16 GB), Ryzen 7 7800X3D, 32 GB of DDR5-6000, Fanxiang
S790 2 TB NVMe, Windows 11 (`rig.json`).

## Qwen4-35B-A3B

Flash-Next's architecture smaller: 40 layers of 256 experts, 35 billion weights; its record is
[qwen4-35b.md](qwen4-35b.md), its files [quants.md](quants.md) (unsloth's) and [models.md](models.md).
The numbers below are single runs of the most likely token, a context of 32,768 unless a line says
otherwise.

**0.1.5** (2026-12-09; the release's engine as the app starts each file, [vs-llamacpp.md](vs-llamacpp.md), "Keyhole
0.1.5"): UD-IQ4_XS writes the code prompt's 3,000-token reply at **244.37 and 243.76 tok/s** and reads that prompt at
957.24 and 934.09; a 100,000-token prompt is read at **1,219.30 tok/s** on UD-IQ4_XS and 1,308.08 on the
4-bit-experts file (a context of 131,072).

**Since 0.1.7** (2026-12-10): on the K-quant files a prompt's piece of 64 to 511 positions computes its VRAM experts by
expert, as a long piece does, and keeps a step's bits (the gates' hashes below, also with the path forced from 9
positions, and by position and by expert the same hash where every piece trades experts). On UD-IQ4_XS with the app's
switches the wiki text read in pieces of 150 went from 557.39 and 556.66 to 667.85 and 668.21 tok/s (559.55 and 559.91
to 674.30 and 674.26 at a context of 262,144 with the old keys in RAM), and the code prompt in pieces of 300 from 420.85
and 419.49 to 542.20 and 542.15, the same text written after each: the rate a tool's result of some hundred tokens is
read at in a session ([qwen-read.md](qwen-read.md), "A short piece's experts by expert, with a step's bits"). On the
4-bit-experts and the 8-bit file, whose step adds the down of all of a position's experts in one sum, only gate and up
go by expert (2026-12-11): the 4-bit-experts file read the wiki text in pieces of 300 at 918.96 and 923.08 tok/s for
825.29 and 827.24, the 8-bit file at 740.09 for 679.89, their gates' hashes the same, by position and by expert the
same hash where every piece trades, and Flash-Next's gate as before ([qwen-read.md](qwen-read.md), "The 4-bit-experts
and 8-bit files' short pieces"). Where a reply's text is drawn,
`KEYHOLE_REJECT=1` (off in the engine unless set; `chat.sh` and the app set it for Qwen4-35B-A3B's exact words with the
head since 2026-12-11) keeps the head's drafts by rejection sampling: some 2.5% more written on the same passes, and
another text for a seed ([qwen4-35b.md](qwen4-35b.md), "The head's drafts kept by rejection sampling,
built").

**The gate.** Each file against the lab's 32-bit reference of its own weights, `verify ... --vram-gb 9
--still`, a token at a time and as a batch: the 8-bit file all 1,840 picks the lab's, the same most
likely token at 46 of 46, KL −1.2e-9, hash `c01cb1a95f03ab1d`; the 4-bit-experts file KL 1.3e-9,
`7b1ae35bde8da98a`; unsloth's UD-Q4_K_M `60a33d67c58763ac`, UD-Q5_K_M `bca5f6ec7b18dfa3`, UD-IQ4_XS
`ccedd55e2892fec9`, UD-Q4_K_XL `381635b3faf68f69`, UD-Q5_K_XL `5cf04e8ebdc5db2d`, UD-Q6_K_XL
`0327825f23a1ce3d` (the commands: [CONTRIBUTING.md](../CONTRIBUTING.md), "The gates"; the results:
[qwen4-35b.md](qwen4-35b.md), "The gate", [quants.md](quants.md), "The gate").

**Each file's speed, like for like** (every file writes the same 600 tokens, the IQ4_NL-experts file's
reply after the code prompt, with the head and the 4-bit word's settings, in one sitting;
[quants.md](quants.md), "The CPU's experts of several inputs, and an AVX2 path"), with the file's mean
KL from the 8-bit file on the code reply:

| File | Written, tok/s | Experts in VRAM | VRAM's share of the written picks | Mean KL from the 8-bit file |
|---|---|---|---|---|
| IQ4_NL experts (made on this PC) | 133.87 | 5,558 | 88.3% | 1.37e-2 |
| UD-IQ4_XS | 134.91 | 6,024 | 90.2% | 1.77e-2 |
| UD-Q4_K_M | 118.21 | 4,276 | 81.0% | 1.20e-2 |
| UD-Q4_K_XL | 119.24 | 4,328 | 81.7% | 9.44e-3 |
| UD-Q5_K_M | 114.99 | 4,355 | 82.1% | 5.90e-3 |
| UD-Q5_K_XL | 106.47 | 3,811 | 78.6% | 4.70e-3 |
| UD-Q6_K_XL | 103.76 | 3,810 | 78.6% | 5.38e-3 |

The K-quant files lose to the IQ4_NL file for two reasons the record gives: VRAM holds fewer and larger
experts, and the CPU's experts take 2.4 to 3.2 ms a written token for its 1.4.

Since 2026-12-06 a slot of VRAM is as large as its layer's expert, not the file's largest: UD-Q4_K_M,
UD-Q4_K_XL and UD-Q5_K_XL, whose experts differ in size by layer, hold more of them. After the
session-like prompt at a context of 65,536, following one kept text: UD-Q4_K_M 4,838 experts in VRAM
for 4,143 and 95.18 and 97.07 tok/s for 89.70 and 92.14; UD-Q4_K_XL 4,635 for 4,197 and 99.94 for 91.66
([quants.md](quants.md), "Slots of each layer's size"). The table above was measured before it.

**Reading and writing after the round of 2026-12-06** (the 4-bit-experts file; the build before against
the build after, in turn, both following one kept drawn text of 600 tokens after the session-like prompt
of 10,000, a context of 65,536; [qwen4-35b.md](qwen4-35b.md), "A round on reading and writing"):

| | Written, tok/s | Read, tok/s | RAM's share of the written picks |
|---|---|---|---|
| before, 5,410 experts in VRAM | 102.27, 102.58 | 799.29, 800.03 | 9.5% |
| after | 107.51 | 848.05 | 7.1% |
| before, 3,955 experts in VRAM (`--vram-gb 7`, as a long context leaves it) | 97.16, 97.20 | 784.93, 785.56 | 17.1% |
| after | 102.37, 102.50 | 827.82, 827.84 | 12.4% |

What went in: a prompt's read no longer waits for the next piece's n-gram rows nor for RAM's room; an
expert's move no longer holds a pass up, and a step moves up to 8; a checking run's commands are made
ahead; the VRAM experts' kernels take their levels from workgroup memory. The kept text has few drafts
(1.41 tokens a pass); a drawn text with more (2.20 a pass) was written at 131.28 tok/s before and 139.11
and 137.55 after all but the moves. A scripted session of eight requests against the server took 13.0 s
for 13.6 (6.6 s of it reading, 6.3 writing). What limits a written token now: a pass's first position
costs 11.3 ms and each further one 2 to 3, and after its picks a pass waits for the CPU's experts at
RAM's rate. Comparing two builds' writing needs one text followed by both: a text depends on which
experts VRAM holds, and that on the GPU memory free at the load.

**A long read at a full context's load** (2026-12-08, 16-bit keys, a context of 262,144, `--vram-gb 3.361`, one run
each; [qwen-read.md](qwen-read.md), "A long read deep in a context"): UD-IQ4_XS read the first 100,000 tokens of this
repository's text at **1,059.98 tok/s** where main `306a229` read them at 838.37, and 120,000 at 1,037.83; the
4-bit-experts file read 140,000 at 1,070.39 for the 996.52 of the build before the indexer's scores of a long run had a
kernel of their own. What went in: UD-IQ4_XS's scratch laid out by the GPU from RAM; the scratch sized so that the
CPU's predicted time is no longer than the GPU's; the store's RAM given to the scratch as the GPU takes it; the CPU
taking VRAM's experts where a pair waits for the GPU; the indexer's scores of a long run in a kernel of their own
(21.83 ms a layer to 4.40 at 261,120 positions, the same words); UD-IQ4_XS's experts by expert a thread a row (two
thirds of the time, the same sums). UD-IQ4_XS's pair-layer now grows from 46 to 50 ms over 120,000 positions where it
grew from 57 to 64 over 100,000; the GPU's part up to the picks is two thirds of it.

**After the fifth round of 2026-12-08, with the drafting head of 2026-12-07** (the 4-bit-experts file, the chat prompt
of 10,000 tokens and 600 tokens drawn, one kept text followed by both builds, the head's 4-bit copy made of its new
release in both; the build before the round, `13057a4`'s engine, with the spare of 1.2 GB it was run with, against
`da90ee6` with the 0.6 GB the launchers and the app now leave; A B A B in one rig job, with the command of
[qwen4-35b.md](qwen4-35b.md), "The drafting head of 2026-12-07", and `KEYHOLE_SPARE_GB` as below):

| | experts in VRAM at the load | Written, tok/s | Read, tok/s |
|---|---|---|---|
| `13057a4`, spare 1.2 GB | 4,970 | 152.04, 151.77 | 1,019.31, 1,015.18 |
| `da90ee6`, spare 0.6 GB | 5,160 | **158.06, 157.75** | **1,033.17, 1,029.84** |

Written 3.9% faster and read 1.4% faster. The round's three parts: a written pass's weights read into the card's cache
beside the kernels that wait ([qwen4-35b.md](qwen4-35b.md), "Weights read into the card's cache"), the VRAM a session
takes made at the load and the spare that follows ([qwen-vram.md](qwen-vram.md), sections 6 and 7), and the CPU's
K-quant experts in tiles, for unsloth's files ([quants.md](quants.md)). The new head itself writes drawn text 7 to 14%
faster than the one before it ([qwen4-35b.md](qwen4-35b.md), "The drafting head of 2026-12-07"). Every gate printed
its hash on `da90ee6`, but the going-back gate (CONTRIBUTING.md) once in 23 runs: its first run gave "the same bits at
0 of 9 rows" and `566e9443fe2b84f3`, after a job of the 4-bit-experts file; the 22 runs after it, three of them after
such a job, gave `2ccb92608d152a86`, as did 6 runs of the build before the round, and one each of the round's
branches alone and of `da90ee6` with `KEYHOLE_FETCH=0` or `KEYHOLE_ONE_PASS=0`. Repeated in one process
(`back --trials`) it parted in none of 64 trials alone and in 6 of 113 with 12 busy loops on the CPU, each time
at a layer whose CPU sums before it were the same, once with the GPU's copy of the layer before's sum other than
the CPU wrote it. The sum goes into VRAM over the card's BAR and the event that tells the GPU is set in RAM: the
engine now reads the sum's last word back before setting it, and 68 trials under the same load all held, at no
cost to the 35B's written speed beyond the runs' spread ([qwen.md](qwen.md#the-going-back-gates-rare-failure)).

**Reading and writing after the fourth round of 2026-12-07** (the same file and text; the round's start `8b63c8f`
against `2442db6`, A B A in one job a load; [qwen4-35b.md](qwen4-35b.md), "A fourth round on reading and writing";
every gate holds its hash):

| | Written, tok/s | Read, tok/s |
|---|---|---|
| `8b63c8f`, 5,356 experts in VRAM | 110.72 | 1,030.07 |
| `2442db6` | 114.73, 114.72 | 1,028.06, 1,026.98 |
| `8b63c8f`, the 1,899 experts a full context of 262,144 leaves VRAM (16-bit keys) | 92.02 | 897.97 |
| `2442db6` | 102.21, 101.64 | 898.80, 898.42 |

A tool result of 256 to 1,024 tokens reads 28 to 35% faster at a full context's load; a long read there is 7.6% faster
once the GPU has taken the store's RAM, some 5 s into the first such read (`KEYHOLE_SCRATCH_RAM=0` turns it off).

**Reading and writing after the second round of 2026-12-06** (the same file, the first round's build
`97ceee3` against `4963b5f`, in turn, the same kept text followed; [qwen4-35b.md](qwen4-35b.md), "A second
round on reading and writing"; every change keeps the sums and their order, and every gate its hash):

| | Written, tok/s | Read, tok/s |
|---|---|---|
| the first round's build, 5,404 experts in VRAM | 106.99, 107.48 | 846.67, 845.24 |
| the second round's | 109.81, 109.66, 109.97 | 1,028.95, 1,029.94, 1,026.11 |
| the first round's, 3,955 experts (`--vram-gb 7`) | 101.89, 102.84 | 805.25, 823.88 |
| the second round's | 104.01, 104.97 | 975.96, 1,015.42 |
| the first round's, the 1,899 experts a full context of 262,144 leaves VRAM (16-bit keys) | 90.28, 91.03 | 666.31, 658.10 |
| the second round's | 91.83, 92.61 | 823.13, 838.99 |

A prompt of 100,000 tokens is read in 100.8 s, 992 tok/s, for 122.8 s, 814; a scripted session of eight
requests takes 11.7 to 11.8 s for 13.0 to 13.1 (reading 5.4 to 5.5 s for 6.7). What went in: a piece's
attention by key head and two more of its kernels, the CPU's product of an expert in tiles of the first-level
cache, a prompt's moves off the read's path, three of a pass's fixed costs, and a served request's
conversation no longer encoded whole (79 ms a request at 250,000 tokens, now 5). The read went 22 to 26%
faster and the written reply 2%: a written token is bound by its pass's layers on the GPU (6.1 ms of a pass
of one position's 11.0) and, at a full context, by the CPU's experts at RAM's rate (the reply 16% slower
there than at the word's load, the read 19%). Of unsloth's files at a full context UD-IQ4_XS wrote 90 tok/s
and read at 792, UD-Q4_K_XL (with 21 GB of RAM, which the launcher now locks for it and UD-Q4_K_M past a
context of 131,072) 79 and 640; the 4-bit-experts file 92 and 831
([quants.md](quants.md), "A context of 262,144 with 16-bit keys").

**Longer replies on the 4-bit and 8-bit files** (600 tokens, the head; [qwen4-35b.md](qwen4-35b.md),
"After the ninth kernel pass and drafts copied from the context", on `4d5c1ad`, a context of 65,536):

| Word | After the code prompt | After the session-like prompt |
|---|---|---|
| 4-bit experts (`qwen4-35b-q4`: the 4-bit head, one piece, the head's list, 16 GB of RAM) | 131.12 tok/s | 109.73 |
| 8-bit (`qwen4-35b-exact`: the 8-bit head, 24 GB of RAM) | 103.73 | 81.36 |

On the same build a file written again (`engine/fixtures/qwen4-35b-copy-again.bin`) goes at 267.94 tok/s
and an edit's old lines at 255.04, where drafts are copied from the context; a scripted Claude Code
session wrote 1,018 tokens at 154.2 tok/s. A real session through the app on the 4-bit word on
2026-12-04 (20 requests, 31,096 tokens): 115.84 tok/s ([qwen4-35b.md](qwen4-35b.md)). Before the
copied drafts and the kernels' later passes the 4-bit word wrote 98 to 120 tok/s
([qwen4-35b.md](qwen4-35b.md), "The experts in 4 bits"), and the 8-bit file 66 to 77.

**What a long context costs a token.** The keys and values of a full context take the room of experts
that VRAM would hold: at a context of 262,144 with 16-bit keys, 3,020 of the 4,934 experts a load put
in VRAM are where the keys go and leave as the context fills. A real session of 262 requests wrote 269,694
tokens at 119.43 tok/s: 130.60 under 16k tokens of prompt, 115.22 from 100k, 108.6 for the 42 requests of
200,000 tokens or more; the GPU's own layers grew 0.19 ms a token across that range, its wait for the
CPU's experts 0.81 and the CPU's experts 1.19 ([qwen4-35b.md](qwen4-35b.md), "What a long context costs
a token"). With 16-bit keys at 120,000 positions: 89.47 tok/s for 80.06 with 32-bit ones, the same most
likely token at 237 of 249 and KL 8.31e-3 ("16-bit keys and values at 120,000 positions"); the engine
holds them in 16 bits past a context of 131,072 (`KEYHOLE_KV16`, set by the app and by `chat.sh`). Keeping
the old keys in RAM, exact, gained nothing on balance as first built; built again to cost nothing until the context
passes its cache of 81,920 positions, with a pool of only the blocks the cache does not hold, a reply's passes at
230,000 positions are some 10% shorter for the same prompt speed, even at 128,000, some 2% slower at 96,000
(`KEYHOLE_KVRAM=1`, which Qwen4-35B-A3B's exact modes set past a context of 131,072; [kv-ram.md](kv-ram.md), "Ported"). Where VRAM
holds a full context's 1,899 experts, the GPU's cache warm-up now reads the next layer's weights while it waits for
the CPU's experts, in the runs where the CPU computes a fifth of the picks or more (`KEYHOLE_WARM=share`, which the
4-bit and 5-bit words set): 4.4 and 5.5% more written there in two jobs, no loss at the word's load
([qwen4-35b.md](qwen4-35b.md), "The cache warm-up where VRAM holds few experts").

**Where its experts sit.** In the 4-bit word VRAM holds about 5,000 of the 10,240 experts (5,400 at a context of
32,768 with the word's settings) and serves 86 to 93% of a token's picks, and 16 GB of RAM holds every other expert, so no token
reads the drive; the CPU computes the rest at RAM's rate (28.6 us an expert in the session of
2026-12-04). In the 8-bit word VRAM holds 2,680 to 3,225 experts, 24 GB of RAM holds 7,154, and a written
token read 0.0 to 0.7 experts from the drive ([qwen4-35b.md](qwen4-35b.md), "Speeds"; the 4-bit word's
figures in "The experts in 4 bits" and [docs/qwen4-35b.md](../docs/qwen4-35b.md), section 9).

**The AVX2 path.** A processor without AVX-512 computes the CPU's experts with AVX2 kernels that give the
same bits (every gate above prints the same hash). Forced on this PC (`KEYHOLE_SIMD=avx2`), the 4-bit word
wrote 136.07 and 134.02 tok/s for 142.25 and 142.49, and Flash-Next's default mode 61.79 for 63.69
([avx2.md](avx2.md)). A processor without AVX-512 was not tried.

**Not re-checked here:** the files on tasks or in a session of the app, never waiting's distance from
exact on the K-quant files, and the 8-bit and unsloth files' gates at a long context
([qwen4-35b.md](qwen4-35b.md) and [quants.md](quants.md), "Not checked").

## Qwen3.8-Flash-Next

### Speed

The default mode (`qwen`): never waiting for the drive, with the drafting head where its file is.
`run` writes 250 tokens after the prompt: `$E run $MFLASH $WARMQ PROMPT --tokens 250 --ctx 32768
--ram-gb 24 --no-wait 0 [--head $HEAD]`, with `KEYHOLE_TIMES=1` for the parts.

| What | With the head | Without |
|---|---|---|
| The code reply (`$F/qwen-code-prompt.bin`, 1,354 tokens) | 66.78 tok/s on `4d5c1ad` (2026-12-04, night: the ninth and tenth kernel passes), where the engine at `9a12c15` wrote 66.24 in the same job (a first pair of the same two engines read 61.70 and 65.46: the job's first run was the slower, so the kernels gave Flash-Next's reply about 1%); 61.2 to 64.0 on 2026-12-02 | 50.6 to 50.9 tok/s |
| The prose reply (`$F/qwen-ref-prose-tokens.bin`, 46 tokens) | not measured since the head's last change | 47.7 to 48.2 tok/s |
| Claude Code sessions (`lab/logparts.py`) | 53.8 tok/s on 2026-12-04, 26 requests and 58,032 tokens (56.2 and 52.7 at contexts under 16k and 16k to 32k; 3.19 tokens a pass, 79% of drafts kept; [client.md](client.md)). Before the moves' copy engine and BAR, on 2026-11-30, 46.9 and 46.3 tok/s in two sessions: 17 requests and 48,788 tokens (47.5, 49.7 and 44.4 at contexts under 16k, 16k to 32k and 32k to 48k; 3.12 tokens a pass, 78% of drafts kept), and 96 requests and 152,696 tokens (47.4, 46.0 and 46.3) | 42.0 tok/s: 51 requests, 62,052 tokens; 44.3, 40.7 and 41.3 |
| Reading a prompt (the code prompt, 1,354 tokens) | | 178.05 tok/s on `4d5c1ad`, where `9a12c15` read 163.33 in the same job (`results/qwen-read.md`, the night of 2026-12-04); 170 to 176 before |

The sessions did different work, so they compare roughly; the replies are one run each in one
sitting. Exact mode and the other modes: [docs/benchmarks.md](../docs/benchmarks.md).

### How far from exact

Never waiting stands in for the experts a token would wait for: 5.2% of a session's picks without
the head, 5.9 and 6.7% with it (its 2.2 GB of VRAM hold fewer experts; the longer session spent
more of its time at large contexts, 7.8% from 32k on). On the kept code reply, the mean
KL from exact is 1.58e-2 without the head and 1.63e-2 with it. Exact mode's gates and hashes:
[CONTRIBUTING.md](../CONTRIBUTING.md), "The gates".

### Where a token's time goes

The code reply without the head, ms a token (`KEYHOLE_TIMES=1`): on the GPU's clock, the layers up
to their picks 8.0, the shared and VRAM experts 3.1, idle until the CPU's sums 5.9, the output 1.2;
on the CPU's, the experts that RAM holds 6.3 (45.7 us an expert, the floor 44.0). In sessions the
CPU's experts take 8.4 to 9.8 ms a token: the longer the context, the fewer experts VRAM holds.

### What limits it now

- **RAM gives the CPU 61 to 63 GB/s**, whatever reads it, where two channels carry 96. A fabric
  clock raised from 2,000 to 2,133 MHz left it the same; what holds it is not known
  ([qwen-kernels.md](qwen-kernels.md), "The RAM's rate").
- **With the head, the moves' packing.** A pass moves about 26 experts out of VRAM and 26 in (144
  MB). The card's copy engine copies the ones that leave beside the draft steps, and the CPU packs
  the ones that come straight into their slots through the card's BAR, so the checking run no
  longer waits for copies, and the moves move about 145 MB a pass through RAM instead of 290. The
  draft steps still wait 0.75 to 0.86 ms a pass for the packing. The copy engine gained about 3%
  on the code reply with the head, and packing into VRAM about 3% more ([qwen.md](qwen.md), "The
  moves on the copy engine" and "The moves packed straight into VRAM").
- **The drive ages a file.** Flash-Next's file read 6.3 GB/s just after it was written again in
  order, 5.1 a day or two later. Each start prints the rate ("the drive: ... GB/s"); written again,
  the file reads as when new ([qwen-read.md](qwen-read.md), "The file written anew").

## The defaults

`chat.sh qwen` (and the app's default): never waiting (`--no-wait 0`), the drafting head where its
file is (`KEYHOLE_HEAD=0` turns it off), 24 GB of RAM for experts, a context of 32,768, 1.2 GB of
GPU memory left for other programs, and the drive's read rule `c2count2rank5`
(`KEYHOLE_READ_RULE=off` for the rule before it). [docs/setup.md](../docs/setup.md) lists every
variable.

`chat.sh qwen4-35b-q4` (Qwen4-35B-A3B's 4-bit-experts file, exact): the head, with its 4-bit copy where
that is there, a checking run in one piece (`KEYHOLE_HALVES=0`), the cache warm-up by the CPU's share
(`KEYHOLE_WARM=share`), the head's list (`KEYHOLE_HEAD_LIST=65536`),
16 GB of RAM for experts, which hold every expert VRAM does not ([qwen4-35b.md](qwen4-35b.md), "The experts in
4 bits"); the 8-bit words set `KEYHOLE_WARM=64` and the list, with 24 GB. Past a context of 131,072 the
keys and values are held in 16 bits (`KEYHOLE_KV16=1`).

In Claude Code sessions (`code.sh`, and the app's setting "Stale steps leave from") the shed of stale
steps is off unless `KEYHOLE_SHED=N` names a mark, since 2026-12-05 (commit `d9001f3`: a step held short is
one the model no longer sees whole).
