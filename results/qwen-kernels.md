# The GPU's part of a written token, kernel by kernel

**Status:** Twenty-two passes (2026-11-26 to 2026-12-08), and between the twentieth and the twenty-first a study of a written pass's hand-off, each appended after the one before, on the GPU's part of a written token kernel by kernel, then on the drive, the RAM, the CPU and a prompt's pieces: the first eight at Qwen3.8-Flash-Next's shapes, the ninth on at Qwen4-35B-A3B's (the seventeenth and eighteenth on a prompt's piece, the nineteenth on a written pass, the twenty-second also on unsloth's UD-IQ4_XS). Later passes correct earlier ones where they say so. [What holds today](#what-holds-today) says what the record supports as of its last pass and which claims were corrected; [The passes, by date](#the-passes-by-date) gives each pass's question and result, and whether a later pass corrected it. The opening that follows them is the first pass's, kept as written. Numbers of the day: [now.md](now.md).

In this file: [In short](#in-short) · [the second pass](#the-second-pass) · [the RAM's rate](#the-rams-rate-63-gbs-whatever-reads-it) · [the third pass](#the-third-pass-vram-for-experts-and-the-code-reply-at-50-toks-behind-two-switches) · [the fourth pass](#the-fourth-pass-the-contexts-positions-take-vram-only-as-the-context-fills) · [the fifth pass](#the-fifth-pass-the-drive-under-a-written-token-and-the-moves-leavers-taken-back-from-vram) · [the sixth pass](#the-sixth-pass-the-cpus-idle-for-its-cache-the-encoding-and-two-prices) · [the seventh pass](#the-seventh-pass-reading-a-prompt) · [the eighth pass](#the-eighth-pass-a-piece-with-the-drive-at-6-gbs) · [the ninth pass](#the-ninth-pass-qwen4-35b-a3bs-shapes) · [the tenth pass](#the-tenth-pass-fewer-dispatches-up-to-the-picks) · [the seventeenth pass](#the-seventeenth-pass-a-prompts-piece-kernel-by-kernel-and-its-attention-by-key-head) · [the eighteenth pass](#the-eighteenth-pass-a-pieces-products-and-its-delta-rules-norms) · [the nineteenth pass](#the-nineteenth-pass-a-written-passs-delta-rule-by-a-relay-down-its-rows-and-its-attention-by-class) · [a written pass's hand-off without its copies](#a-written-passs-hand-off-without-its-copies)

## What holds today

What this record supports as of its last pass (2026-12-08), at Qwen4-35B-A3B's shapes unless a line says Flash-Next's, on
the builds each pass names; release 0.1.8's numbers (2026-12-11), of a later engine, are in [now.md](now.md).

- **The card's memory.** A plain read gets 565 to 568 GB/s of the rated 576, the step's Q8_0 kernel 547 to 561 on a
  matrix of 36 MB or more ([In short](#in-short), Flash-Next's shapes), distinct matrices in a row 534: a product's floor
  is taken at 540 ([the GPU's side](#the-gpus-side-a-pass-of-its-own)). The large products run at it: the linear layers'
  input 1.519 ms a step for 1.493 (the twenty-first), the output matrix 0.97 for 1.00 ([the profile of a step](#the-profile-of-a-step)).
- **A pass.** kbench: a step's layers up to their picks 5.64 ms, its shared and VRAM experts 1.89 to 1.90 (the
  twenty-first), its output 1.01 ([the profile](#the-profile), the fourteenth). The engine, the 4-bit-experts file at the
  word's load: a pass of one position 5.44 and 5.45 ms up to the picks and 1.89 of experts, of four 7.85 and 3.73
  ([the engine](#the-engine-4)); on UD-IQ4_XS, of eight 9.96 to 9.47 up to the picks ([runs of five to eight](#runs-of-five-to-eight-positions)).
  Release 0.1.8 on UD-IQ4_XS, a pass of four, 14.9 ms: 7.19 up to the picks, the experts 4.08, drafting 1.42, the
  output 0.92, the wait for the CPU's sums 0.47 ([now.md](now.md#where-a-passs-time-goes)).
- **Above the floor of their bytes**, a step's 40 layers in the step (`kbench kinds 10300`, the twenty-first pass): the
  delta rule 0.562 ms (0.233 of bytes), the four mixer products 0.933 (0.66), the indexer's five kernels 0.333 (0.073),
  the attention's scores, classes and join 0.402, the router's product 0.272 (0.078) and its picks 0.189, the two
  write-backs 0.207 (0.023), the linear layers' output product 0.590 (0.495).
- **The VRAM experts' gate and up** read 195 GB/s, 1.69 ms of a step for 0.61 of bytes, until the ninth pass asked for
  a thread's whole walk at once ([the profile of a step](#the-profile-of-a-step)) and the sixteenth took the levels from
  workgroup memory, 8 to 12% off ([why the constant array was slow](#why-the-constant-array-was-slow-kbench-isa)). In a
  run of four on UD-IQ4_XS, the positions together, 50.7 us a layer where each expert read once would take 49.8; down
  does not wait on the experts' bytes ([on real routing](#a-short-runs-vram-experts-on-real-routing)).
- **A prompt's piece** of 1,024 at 8,192, up to its picks in kbench: 816.93 and 820.18 ms to 662.37 and 662.29 by the
  attention by key head ([the seventeenth](#built-a-pieces-attention-by-key-head-kattend_group)), 624.04 and 626.84 with
  the halving by pairs and the norms eight at a time ([the eighteenth](#the-eighteenth-pass-a-pieces-products-and-its-delta-rules-norms)).
  Since 2026-12-09 runs of 512 positions or more take the card's matrix units for their dense products but the output
  ([qwen-read.md](qwen-read.md#a-long-pieces-products-on-the-cards-matrix-units-2026-12-09)): the batch's kernel serves shorter pieces.
- **The RAM** gives 63 GB/s to whatever reads it from two threads on, a Flash-Next expert at least 44.0 us
  ([the RAM's rate](#the-rams-rate-63-gbs-whatever-reads-it)); not the fabric clock (2,000 to 2,133 MHz, the rate stayed);
  what holds it is not known. All of 2026-12-04 it read 66.3 to 66.9, why is not known, with no drift in 33 minutes and
  the drive at 5.3 to 6 GB/s taking about 4.8 of it ([whether the rate drifts](#whether-the-rate-drifts-in-a-sitting-and-the-drives-share-of-it-2026-12-04)); now.md gives 61 to 63.
- **Built and on**, each switch turning its change off: `KEYHOLE_BACK=0` (the leavers back from VRAM); `KEYHOLE_HEAD_AHEAD=0`,
  `KEYHOLE_BEHIND=0`, `KEYHOLE_GUESS=0` (the head's draft step encoded ahead, its catch-up behind the output, the first
  step on a guess); `KEYHOLE_LEVELS=0` (the levels in workgroup memory); `KEYHOLE_GROUP=0`, `KEYHOLE_TRADE=0`,
  `KEYHOLE_NORMS=0` (a piece's attention by key head, halving by pairs, norms eight at a time); `KEYHOLE_RELAY=0`,
  `KEYHOLE_HOIST=0`, `KEYHOLE_RELAY_SHORT=0` (the delta rule's relay, its norms outside the walk, runs to eight);
  `KEYHOLE_CLASS=0` (the attention by class); `KEYHOLE_QUAD_AHEAD=0`; `KEYHOLE_HAND=0`, `KEYHOLE_JOIN=0` (the hand-off);
  `KEYHOLE_FETCH=0`, `KEYHOLE_ONE_PASS=0`; `KEYHOLE_TOGETHER=0`, `KEYHOLE_NARROW=0`, `KEYHOLE_FIVE_SIX=0`,
  `KEYHOLE_REPLAY=0` (the twenty-second's). With no switch in the engine (kbench keeps what they replaced): the first,
  second, seventh, ninth, tenth, fourteenth and fifteenth passes' kernels, exact-size memory, the experts in the keys'
  buffers. Off unless set: `KEYHOLE_IQ4`, and `KEYHOLE_KV16`, which the app sets for Qwen4-35B-A3B past 131,072 (now.md).
- **The standing verdict.** "Nothing here was found that takes 0.4 ms off a step with its bits kept": each small kernel
  is a few microseconds a dependent dispatch pays, forty times a step (the twentieth). The twenty-first then took 0.30
  ms off a pass of one position's layers up to their picks, no kernel's arithmetic changed. Getting h′ and the picks
  into RAM costs 4 to 5 us a layer however it is done ([the hand-off](#a-written-passs-hand-off-without-its-copies)).
  Where the CPU's experts set the pass, what the GPU gives back becomes a longer wait for their sums. Flash-Next's last
  profile is the second pass's, 3.1 ms of 10.4 above the floor ([its verdict](#what-is-left-above-the-floor-on-the-gpus-side-and-the-verdict)).

**Corrected since** (the earlier claim, then where it was overturned):
- "Nearly mined out" ([the first pass](#what-is-left-and-where-at-10065-positions-after-the-four-rewrites)): four more rewrites, 11.9 to 10.4 ms ([the second](#the-gpus-side-a-pass-of-its-own)).
- The levels in workgroup memory, 0.6 ms slower ([the first](#what-was-tried-and-did-not-help)): kept, 8 to 12% off a pass's experts ([the sixteenth](#why-the-constant-array-was-slow-kbench-isa)).
- RAM's 62.8 GB/s, 44.0 us an expert ([the second](#the-rams-rate-63-gbs-whatever-reads-it)): 66.3 to 66.9 and 41.3 to 41.7 on 2026-12-04 ([its later section](#whether-the-rate-drifts-in-a-sitting-and-the-drives-share-of-it-2026-12-04)).
- A context's size taking its VRAM at load ([the second](#a-context-of-up-to-131072-positions-and-what-a-size-costs)): taken as it fills, 3,470 experts for 1,165 at 131,072 ([the fourth](#the-gain)).
- Runs of 7 and 8 on the kernel of 4, not built ([the ninth](#not-done-not-checked-the-ninth-pass)): built ([the tenth](#runs-of-7-and-8)).
- A step's attention cut by columns, nothing ([the ninth](#built-and-dropped-a-steps-attention-in-parts)): by class, 0.298 and 0.312 ms to 0.214 ([the nineteenth](#the-attention-by-class-kattend_class-kattend_join)).
- The write-backs asked for at once moved bits ([the tenth](#built-and-not-kept-the-write-backs-asked-for-at-once)): built with them ([the fourteenth](#built-the-write-backs-asked-for-at-once-kafter_moe_at-kafter_mixer_at)).
- No faster step's delta rule ([the fourteenth](#built-the-delta-rule-of-runs-in-registers-kdelta_runs), [the fifteenth](#measured-and-priced-again)): the relay, 0.730 to 0.521 ms ([the nineteenth](#the-delta-rule-by-a-relay-kdelta_relay)); later runs to eight, where `delta_runs` served ([the twenty-second](#runs-of-five-to-eight-positions)).
- The first draft step behind the output, 0.38 ms (2.8%) and 0.49 (3.6%) a pass ([the eleventh](#priced-not-built-the-first-draft-step-behind-a-checking-runs-output), [the twelfth](#priced-not-built)): built, 1 to 2% ([the thirteenth](#where-the-049-ms-went)).
- The delta rule's copies behind the hand-off, at most 0.27 ms ([the sixteenth](#priced-not-built-2)): written behind the picks they cost as much ([the nineteenth](#built-and-not-kept)).
- h′ and the picks written by their kernels, 0.159 ms ([the twentieth](#priced-not-built-3)): the copies' time moved and did not come off whole ([the hand-off](#a-written-passs-hand-off-without-its-copies)).
- The twelfth's and thirteenth's drawn tok/s: not the model's, the attention's budget 20 positions for 2,048 ([the twelfth](#built-a-passs-work-behind-its-output-keyhole_behind), [the thirteenth](#main-against-the-branch)).

**Not checked**, from the last passes' own lists ([twenty-first](#not-done-not-checked-the-twenty-first-pass), [twenty-second](#not-done-not-checked-the-twenty-second-pass)):
Flash-Next's speed with the nineteenth to twenty-second passes' changes (its gates ran); with the twenty-first's and
twenty-second's, drawn text, a served session, never waiting, the other files' speeds, the fetches elsewhere; why down
does not wait on the experts' bytes; the replay's own time; what holds the RAM at 63 GB/s and what moved it on
2026-12-04; why kbench reads a step 0.5 to 0.8 ms above the engine (the ninth); why a first draft step begins about
0.15 ms late after an idle (the twelfth); the machine code on another driver than AMD 26.11.2 (the fourteenth).

## The passes, by date

A row a pass, linked to its first section; the unnumbered study of a written pass's hand-off sits between the twentieth
and the twenty-first. A date is the pass's own where it gives one, otherwise the day the pass was added to this file.
"Later" names a pass that corrected the row or carried its work on.

| pass | date | shapes | the question | the main result | later |
|---|---|---|---|---|---|
| [first](#in-short) | 2026-11-26 | Flash-Next | where the GPU's part of a written token goes | four rewrites with the bits: the layers up to their picks 17.51 to 11.93 ms at 10,065 positions (kbench) | the second ("nearly mined out"), the sixteenth (the levels in workgroup memory) |
| [second](#the-second-pass) | 2026-11-26 | Flash-Next | the CPU's experts, the wait rule, the GPU again, contexts to 131,072 | RAM 63 GB/s whatever reads it, 44.0 us an expert; the layers up to their picks 11.8 to 10.4 ms | its section of 2026-12-04 (the RAM that day), the fourth (a context's VRAM) |
| [third](#the-third-pass-vram-for-experts-and-the-code-reply-at-50-toks-behind-two-switches) | 2026-11-26 | Flash-Next | VRAM for experts, toward 50 tok/s on the code reply | exact-size memory: 3,013 experts for 2,891, 44.0 tok/s for 41.9; 50.0 and 51.0 behind two switches | |
| [fourth](#the-fourth-pass-the-contexts-positions-take-vram-only-as-the-context-fills) | 2026-11-26 | Flash-Next | the context's positions taking VRAM only as it fills | 3,470 experts for 1,165 at a context of 131,072; 44.4 tok/s for 36.6 | |
| [fifth](#the-fifth-pass-the-drive-under-a-written-token-and-the-moves-leavers-taken-back-from-vram) | 2026-11-28 | Flash-Next | the drive under a written token | the moves' leavers taken back from VRAM: the scripted session 30.9 to 33.6 tok/s | |
| [sixth](#the-sixth-pass-the-cpus-idle-for-its-cache-the-encoding-and-two-prices) | 2026-11-28 | Flash-Next | the CPU's idle for its cache, the encoding | the pull of 3 experts a layer 1.9% by tok/s for 3.7% priced; not kept | |
| [seventh](#the-seventh-pass-reading-a-prompt) | 2026-11-29 | Flash-Next | a prompt's batch kernels | a piece's products 1,685 to 1,089 ms (kbench); the prompt no faster, the drive's | the eighth (the drive at 6 GB/s); the matrix units from 512 positions ([qwen-read.md](qwen-read.md#a-long-pieces-products-on-the-cards-matrix-units-2026-12-09)) |
| [eighth](#the-eighth-pass-a-piece-with-the-drive-at-6-gbs) | 2026-11-29 | Flash-Next | a piece with the drive at 6 GB/s | still the drive's: busy 6.18 s of 6.5 at 5.73 GB/s | |
| [ninth](#the-ninth-pass-qwen4-35b-a3bs-shapes) | 2026-12-04 | Qwen4-35B-A3B | its shapes' profile | the VRAM experts' gate and up asking for a thread's whole walk: 2.46 to 2.03 ms a pass of one position; the code prompt 120.59 to 128.67 tok/s | the tenth (runs of 7 and 8), the nineteenth (a step's attention) |
| [tenth](#the-tenth-pass-fewer-dispatches-up-to-the-picks) | 2026-12-04 | Qwen4-35B-A3B | fewer dispatches up to the picks | the mixers in one kernel, the picks: the code prompt 129.45 to 131.28 tok/s | the fourteenth (the write-backs) |
| [eleventh](#the-eleventh-pass-the-heads-draft-step) | 2026-12-04 | Qwen4-35B-A3B, the head | the head's draft step | some 0.44 ms on the GPU against 0.25 of bytes; encoded ahead, about 0.07 ms a later step | the thirteenth (its price) |
| [twelfth](#the-twelfth-pass-what-a-passs-first-draft-step-waits-for) | 2026-12-04 | Qwen4-35B-A3B, the head | what a pass's first draft step waits for | the GPU begins about 0.15 ms late after an idle; work behind the output, about 0.07 ms a pass | the thirteenth (its price); its drawn runs' budget |
| [thirteenth](#the-thirteenth-pass-the-next-passs-first-draft-step-on-a-guess-behind-the-output) | 2026-12-05 | Qwen4-35B-A3B, the head | the first draft step on a guess | its wait 0.47 to 0.56 ms a pass to 0.01; 1 to 2% for the 3.6% priced | its drawn runs' budget |
| [fourteenth](#the-fourteenth-pass-a-kernels-machine-code-and-two-rewrites-with-their-bits) | 2026-12-05 | Qwen4-35B-A3B | the driver's machine code | the delta rule of runs and the write-backs with their bits: `chat.bin` 115.60 and 116.26 to 118.96 tok/s, prompts read 16 to 20% faster | the nineteenth (a step's delta rule), the twenty-second (runs to eight on the relay) |
| [fifteenth](#the-fifteenth-pass-the-routers-picks-and-what-was-priced-after-the-fourteenth) | 2026-12-05 | Qwen4-35B-A3B | the router's picks | by ranks and merges: 0.246 and 0.252 to 0.181 and 0.191 ms a step in the step | |
| [sixteenth](#the-sixteenth-pass-what-a-pass-waits-for-after-its-picks-and-the-iq4_nl-levels-in-workgroup-memory) | 2026-12-06 | Qwen4-35B-A3B | what a pass waits for after its picks | the IQ4_NL levels in workgroup memory: a pass's shared and VRAM experts 8 to 12% shorter | the nineteenth (its price of the copies) |
| [seventeenth](#the-seventeenth-pass-a-prompts-piece-kernel-by-kernel-and-its-attention-by-key-head) | 2026-12-06 | Qwen4-35B-A3B, a prompt's piece | a piece kernel by kernel | the attention by key head: the chat prompt 822.69 to 935.65 tok/s | the eighteenth |
| [eighteenth](#the-eighteenth-pass-a-pieces-products-and-its-delta-rules-norms) | 2026-12-06 | Qwen4-35B-A3B, a prompt's piece | a piece's products and its delta rule's norms | the halving by pairs, the norms eight at a time: 974.44 to 997.85 tok/s | the matrix units from 512 positions ([qwen-read.md](qwen-read.md#a-long-pieces-products-on-the-cards-matrix-units-2026-12-09)) |
| [nineteenth](#the-nineteenth-pass-a-written-passs-delta-rule-by-a-relay-down-its-rows-and-its-attention-by-class) | 2026-12-07 | Qwen4-35B-A3B | a written pass's delta rule and attention | the relay, 0.730 to 0.521 ms of a step in the step; with the attention by class, 106.40 to 109.16 tok/s | the twentieth and the twenty-second (the relay's later forms) |
| [twentieth](#the-twentieth-pass-a-short-runs-mixers-down-products-asking-ahead-and-the-delta-rules-relay-with-a-runs-norms-outside-its-walk) | 2026-12-07 | Qwen4-35B-A3B | what is left above the floor up to the picks | runs of three and four 0.21 to 0.36 ms less up to the picks; nothing found that takes 0.4 ms off a step | the hand-off (its price of h′ and the picks) |
| [the hand-off](#a-written-passs-hand-off-without-its-copies) | 2026-12-07 | Qwen4-35B-A3B | a layer's hand-off between the GPU and the CPU | the picks written by their kernel, the CPU's sum into VRAM: 115.78 and 115.54 to 117.29 tok/s at the word's load | |
| [twenty-first](#the-twenty-first-pass-weights-read-into-the-cards-cache-beside-the-kernels-that-wait-and-a-layers-mixer-and-the-rest-in-one-compute-pass) | 2026-12-08 | Qwen4-35B-A3B | weights read into the cache beside the kernels that wait; one pass a layer | a pass of one position's layers up to their picks 5.74 and 5.75 to 5.44 and 5.45 ms | |
| [twenty-second](#the-twenty-second-pass-a-short-runs-experts-with-its-positions-together-and-unsloths-short-rows-by-eight-threads) | 2026-12-08 | Qwen4-35B-A3B, UD-IQ4_XS and the 4-bit-experts file | a short run's experts, short rows, runs of five to eight, the state's copies | written 3.9 to 4.1% more on UD-IQ4_XS; 6,297 to 6,512 experts in VRAM with the state in two copies | |

From here to its "Not done" is the first pass as it was written on 2026-11-26, at Qwen3.8-Flash-Next's shapes: its "In short" and "A written token on main now" are that day's summary, kept as written, and [What holds today](#what-holds-today) is what holds now.

A study of 2026-11-26. The question:
where the GPU's part of a written token goes, which kernels run above the floor their bytes
set, and the largest of those rewritten, each with its gain and what it does to the bits.

## In short

- **The kernels were not at their floor, and the memory was not at its limit.** The card reads
  565 to 568 GB/s (98% of its rated 576), and the step's Q8_0 kernel reads 547 to 561 GB/s on
  any matrix of 36 MB or more. The 488 GB/s of record was the products measured alone by kind
  (8.33 ms here). Inside a step they took 10 to 10.8 ms, and the rest of the layer up to the
  picks had four kernels far above their bytes.
- **Four rewrites, all keeping the bits, are on main.** On kbench (the step
  as qwen4.rs submits it, random weights in the file's shapes, one job, all four switched off
  and on), the layers up to their picks take:

  | position | before | after |
  |---|---|---|
  | 2,000 | 15.71 ms | 11.25 |
  | 10,065 | 17.51 | 11.93 |
  | 17,000 | 17.94 | 12.21 |

  The shared and VRAM experts went from 4.26 to 2.72 ms, the output from 1.31 to 1.26. The
  real engine's numbers are in each rewrite's section. The scripted session, never
  waiting, went 26.0 → 27.6 tok/s written after the first rewrite, 29.1 after the second and
  30.8 after the third and fourth.
- **What is left** above the floor of its bytes at 540 GB/s, up to the picks: about 4.5 ms of
  11.7 at 10,000 positions, in pieces of 0.7 ms or less ("What is left", below). The largest,
  the hc products, belong to the forward pass.
- **The second position of a short run** cost 7 ms because a run of 2 to 8 positions took the
  batch's product kernel. One row and 8 positions a workgroup, the same bits, bring it to 2.4
  ms. It was built from the recipe (main 77d4b7f). On the engine, a run of
  2 went 20.8 → 16.4 ms and a run of 4 22.8 → 18.8.

## A written token on main now (bf43535 and 77d4b7f), kernel by kernel

`kbench step POS 1 10` and `kbench kinds POS`, ms a written token, at positions 2,000 and 10,065.
The columns:
- **timestamped**: the kernel in a pass of its own with a timestamp after it, which adds 1 to
  1.6 us a kernel; the rate is the bytes over this time.
- **alone**: all of a kind's runs one after another in one pass, on the step's own buffers.
- **in the step**: what leaving the kind out of the step's one pass takes off. These sum to the
  step: 14.82 ms against 14.72 at 2,000, and 15.37 against 15.37 at 10,065.
- **above**: in the step, less the floor.
- **floor**: the bytes at 540 GB/s. For a product the bytes are its weights; for the rest, what
  the kernel must touch once.

| kernel (runs a token) | MB | floor | timestamped (GB/s) | alone | in the step | above | at 10,065: in the step | above |
|---|---|---|---|---|---|---|---|---|
| linear: q,k,v,z,b,a Q8_0 16480x2560 (36) | 1,614 | 2.99 | 3.25 (497) | 2.96 | 3.05 | 0.06 | 3.03 | 0.04 |
| linear: out Q8_0 2560x6144 (36) | 602 | 1.11 | 1.45 (414) | 1.17 | 1.34 | 0.22 | 1.34 | 0.22 |
| output: logits Q8_0 248320x2560 (1) | 675 | 1.25 | 1.22 (556) | 1.21 | 1.23 | 0 | 1.21 | 0 |
| VRAM experts: gate, up IQ4_NL (48, 6 in VRAM) | 531 | 0.98 | 1.13 (468) | 1.11 | 1.10 | 0.11 | 1.09 | 0.11 |
| delta rule (36) | 226 | 0.42 | 0.55 (410) | 0.70 | 0.92 | 0.50 | 0.90 | 0.48 |
| attention: q,k,v Q8_0 13312x2560 (12) | 434 | 0.81 | 0.93 (470) | 0.82 | 0.82 | 0.01 | 0.81 | 0 |
| hc_attn_down Q8_0 324x10240 (48) | 169 | 0.31 | 0.82 (207) | 0.78 | 0.79 | 0.48 | 0.76 | 0.45 |
| attention: attend (12) | 98 / 101 | 0.18 / 0.19 | 0.79 (125) | 0.74 | 0.72 | 0.54 | 0.87 | 0.69 |
| VRAM experts: down IQ4_NL (48) | 265 | 0.49 | 0.70 (378) | 0.63 | 0.62 | 0.13 | 0.63 | 0.13 |
| hc_ffn_down IQ4_NL 324x10240 (48) | 90 | 0.17 | 0.68 (133) | 0.64 | 0.61 | 0.44 | 0.62 | 0.45 |
| indexer: select (12) | 0 / 15 | 0 / 0.03 | 0.04; 0.57 at 10,065 | 0.01 | 0.01 | 0.01 | 0.54 | 0.51 |
| router: picks (48) | 0.2 | 0 | 0.47 | 0.39 | 0.45 | 0.45 | 0.43 | 0.43 |
| hc_attn_up Q8_0 10240x320 (48) | 167 | 0.31 | 0.53 (317) | 0.43 | 0.43 | 0.12 | 0.42 | 0.11 |
| shared: gate, up Q8_0 1280x2560 (48) | 167 | 0.31 | 0.49 (339) | 0.38 | 0.37 | 0.06 | 0.39 | 0.08 |
| attention: out Q8_0 2560x6144 (12) | 201 | 0.37 | 0.42 (483) | 0.39 | 0.40 | 0.03 | 0.37 | 0 |
| hc_ffn_up IQ4_NL 10240x320 (48) | 88 | 0.16 | 0.42 (212) | 0.30 | 0.27 | 0.10 | 0.27 | 0.11 |
| router bf16 513x2560 (48) | 126 | 0.23 | 0.42 (302) | 0.31 | 0.31 | 0.08 | 0.30 | 0.07 |
| after_mixer: write-back, norm (48) | 9 | 0.02 | 0.37 | 0.21 | 0.34 | 0.32 | 0.33 | 0.32 |
| after_moe: write-back, norm (47) | 9 | 0.02 | 0.37 | 0.21 | 0.33 | 0.32 | 0.34 | 0.32 |
| shared: down Q8_0 2560x640 (48) | 84 | 0.15 | 0.33 (252) | 0.21 | 0.21 | 0.05 | 0.22 | 0.06 |
| lowrank (96) | 0.4 | 0 | 0.27 | 0.07 | 0.08 | 0.08 | 0.10 | 0.10 |
| combine (96) | 9 | 0.02 | 0.20 | 0.07 | 0.04 | 0.03 | 0.03 | 0.02 |
| swiglu (48) | 0.4 | 0 | 0.11 | 0.03 | 0.06 | 0.06 | 0.03 | 0.03 |
| indexer: q,k bf16 640x2560 (12) | 39 | 0.07 | 0.11 (371) | 0.04 | 0.07 | 0 | 0.10 | 0.02 |
| conv (36) | 15 | 0.03 | 0.09 | 0.04 | 0.07 | 0.04 | 0.07 | 0.05 |
| indexer prep, pool; attention prep (36) | 2 | 0 | 0.10 | 0.04 | 0.11 | 0.11 | 0.02 | 0.02 |
| n-gram (4), first (1), output's small (5) | 24 | 0.04 | 0.10 | 0.08 | 0.09 | 0.05 | 0.15 | 0.10 |

The delta rule's three numbers disagree (0.55 timestamped, 0.70 alone, 0.92 left out of the
step). Its cost is uncertain to 0.2 ms. Leaving it out may also take off write-backs of its
state, 3.1 MB a layer written each token, that land on later kernels.

Not in any kernel: a command buffer a layer with the CPU's sum copied in (2.45 ms with no CPU
work; 13 to 23 us a layer beside the CPU's part), h′ and the picks to RAM 0.10 ms, the logits
to RAM 0.02 ms. Totals, on the step as qwen4.rs submits it (`kbench engine POS 1 10`):

| | position 2,000 | 10,065 | 17,000 |
|---|---|---|---|
| up to the picks | 11.25 ms | 11.93 | 12.21 |
| shared and VRAM experts | 2.71 | 2.72 | 2.72 |
| output | 1.26 | 1.25 | 1.26 |

## How it was measured

`engine/src/bin/kbench` builds the step's GPU side with no model file:
- the fixed weights are random numbers in the file's shapes and qwen4.rs's layouts;
- every kernel is qwen4_kernels.rs's, built with qwen4.rs's constants;
- each layer is dispatched and submitted as qwen4.rs's `step_inner` does it (a pass for the
  mixer, one for the rest, one for the experts, a command buffer a layer, the events);
- 6 of the 10 picks are in VRAM.

It reproduces the engine's clock. Up to the picks it gives 15.17 ms at position 1,600 and
17.48 at 10,065, where the engine gives 14.9 at a context of 1,600 and 17.4 at 10,000. The
shared and VRAM experts take 4.25 (the engine 4.5) and the output 1.31 (the engine 1.3).
The benchmark began from an earlier uncommitted one (commit bbfbe14 says so).

```
K=engine/target/release/kbench.exe
$K engine POS 1 10            the step as qwen4.rs submits it: KEYHOLE_TIMES's four parts on the GPU's clock
$K step POS [COUNT] 10        every kernel and copy with a timestamp after it (about 1 us a kernel more)
$K kinds POS                  each kind alone, and what leaving it out of the step takes off
$K mem; $K chains; $K gaps    the memory's rate; 4 GB of the step's matrices shape by shape; dispatch and hand-off costs
$K rewrites                   every rewrite's bits against the kernel it replaced, on random inputs
KBENCH_ROUTED=old KBENCH_ATTEND=old KBENCH_PICK=old KBENCH_SELECT=old $K engine 10065 1 10    the kernels as they were
```

All outputs are in `results/cache/qwen-kernels/` (k2-* before the rewrites, k14-* and k15-*
after them).

## The profile, before and after

`kbench step POS 1 10`: ms a written token, each kernel in a pass of its own with a timestamp
after it. The floor is the bytes at 540 GB/s. For a product the bytes are its weights; for
the rest they are what the kernel must touch once (the attention: the keys and values it
reads).

| kernel (runs a token) | MB | floor | 2,000 before | 10,065 before | 2,000 after | 10,065 after | 17,000 after |
|---|---|---|---|---|---|---|---|
| linear: q,k,v,z,b,a Q8_0 16480x2560 (36) | 1,614 | 2.99 | 4.06 | 4.06 | 3.25 | 3.24 | 3.25 |
| attention: attend (12) | 98 | 0.18 | **2.87** | **3.90** | 0.79 | 0.90 | 0.89 |
| VRAM experts: gate, up (48) | 531 | 0.98 | 2.03 | 2.03 | 1.13 | 1.13 | 1.13 |
| VRAM experts: down (48) | 265 | 0.49 | 1.21 | 1.21 | 0.70 | 0.69 | 0.70 |
| linear: out Q8_0 2560x6144 (36) | 602 | 1.11 | 1.62 | 1.62 | 1.45 | 1.45 | 1.45 |
| router: picks (48) | 0.2 | 0 | **1.37** | **1.37** | 0.47 | 0.47 | 0.47 |
| output: logits Q8_0 (1) | 675 | 1.25 | 1.26 | 1.26 | 1.22 | 1.21 | 1.22 |
| attention: q,k,v Q8_0 13312x2560 (12) | 435 | 0.81 | 1.09 | 1.09 | 0.93 | 0.92 | 0.92 |
| hc_attn_down Q8_0 324x10240 (48) | 169 | 0.31 | 0.82 | 0.82 | 0.82 | 0.82 | 0.84 |
| indexer: select (12) | 15 at 10,065 | 0.03 | 0.04 | **0.81** | 0.04 | 0.57 | 0.88 |
| hc_ffn_down IQ4_NL 324x10240 (48) | 90 | 0.17 | 0.69 | 0.69 | 0.68 | 0.68 | 0.68 |
| delta rule (36) | 226 | 0.42 | 0.61 | 0.61 | 0.55 | 0.55 | 0.55 |
| hc_attn_up Q8_0 10240x320 (48) | 167 | 0.31 | 0.55 | 0.55 | 0.53 | 0.53 | 0.53 |
| shared: gate, up Q8_0 (48) | 167 | 0.31 | 0.52 | 0.53 | 0.49 | 0.49 | 0.49 |
| attention: out Q8_0 2560x6144 (12) | 201 | 0.37 | 0.50 | 0.50 | 0.42 | 0.41 | 0.41 |
| router bf16 513x2560 (48) | 126 | 0.23 | 0.45 | 0.45 | 0.42 | 0.41 | 0.42 |
| hc_ffn_up IQ4_NL 10240x320 (48) | 88 | 0.16 | 0.43 | 0.43 | 0.42 | 0.42 | 0.42 |
| after_moe, after_mixer (95) | 18 | 0.03 | 0.74 | 0.74 | 0.74 | 0.75 | 0.74 |
| shared: down Q8_0 (48) | 84 | 0.16 | 0.35 | 0.35 | 0.33 | 0.33 | 0.33 |
| lowrank, combine (192) | 9 | 0.02 | 0.41 | 0.41 | 0.47 | 0.41 | 0.41 |
| indexer q,k bf16, prep, pool; attention prep; conv; swiglu; n-gram; first (~180) | 60 | 0.11 | 0.51 | 0.50 | 0.47 | 0.47 | 0.48 |
| **all kernels** | 5,647 | 10.46 | 22.17 | 23.95 | 16.34 | 16.88 | 17.22 |

What is in no kernel at all:
- **A command buffer a layer and the CPU's sum copied in: 2.45 ms a token.** That is with the
  CPU's part taking no time: the GPU waits for the CPU to encode and submit the next layer. In
  the engine this time is inside "idle until the CPU's sums". When the CPU is the slower side,
  as in every written token, the hand-off adds only 13 to 23 us a layer beside the CPU's own
  work (`kbench gaps`: the round trip is 59 us at 0 us of CPU work, 113 to 123 us at 100 us),
  0.6 to 1.1 ms a token.
- **h′ and the picks copied to RAM: 0.10 ms.** There is no read-back of the picks: the CPU
  reads mapped RAM after an event.
- **The embedding and n-gram rows from RAM: 0.01 ms.** The logits to RAM: 0.02.
- **A dispatch after one it depends on costs 1.07 to 1.10 us alone** (`kbench gaps`). The step
  has 1,066 dispatches, about 650 of them before the picks. In a pass of its own a dispatch
  costs 4.0 us, and with a timestamp after it 6.6. qwen4.rs puts a part's kernels in one pass,
  so the 1.1 us applies.
- **Encoding and submitting on the CPU: 2.6 to 3.0 ms a token**, hidden behind the GPU. The
  engine's own figure is 4.2.
- **The sum.** The kernels of the layers up to their picks add to 16.76 ms with their
  timestamps, against 15.70 in the engine's way, before the rewrites at 2,000. The timestamps
  cost about 1.6 us a kernel. The shared and VRAM experts add to 4.22 against 4.25, and the
  output to 1.32 against 1.31. Without timestamps, all 1,066 kernels in one pass with no
  hand-off: 20.69 ms before and 15.37 after at 10,065 (`kbench kinds`). Leaving each kind out
  in turn, the parts sum to 15.37 after, so nothing is missing.

## The memory's rate

`kbench mem` and `kbench chains`, GB/s, best and median of 5 or 3:

- **A plain read (a sum of every word):**
  - 64, 256 or 1,024 threads a workgroup, the grid striding through the buffer: 556 to 567 at
    0.1 GB and 563 to 567 from 0.4 to 2.1 GB. Over 4 GB, as four dispatches: 566 to 568.
  - 4 loads in flight a thread with 16 groups a CU, or 1,024 threads: 538 to 544, worse.
  - A contiguous chunk for each workgroup: 424 to 554, worse.
- **A copy** (bytes read plus written): 506 to 525 by copy_buffer_to_buffer, 470 by a kernel.
- **The step's Q8_0 kernel** on one matrix of 100 MB to 2.1 GB: 546 to 561. Four rows a
  workgroup of 256 (rewrites::q8_wide): the same.
- **4 GB of distinct matrices of each of the step's shapes**, one after another with a barrier,
  so that nothing is read twice from the 64 MB cache:

  | matrix | MB | GB/s | us a matrix |
  |---|---|---|---|
  | shared down 2560x640 | 1.74 | 376 | 4.6 |
  | shared gate, up 1280x2560 | 3.48 | 444 | 7.8 |
  | hc down 324x10240 | 3.53 | 224 | 15.8 |
  | hc up 10240x320 | 3.48 | 400 | 8.7 |
  | out 2560x6144 | 16.7 | 518 | 32.3 |
  | attention q,k,v 13312x2560 | 36.2 | 541 | 66.9 |
  | linear q,k,v,z,b,a 16480x2560 | 44.8 | 547 | 81.9 |
  | logits 248320x2560 | 675 | 558 | 1,211 |

**So 488 GB/s is not the card's limit for our read.** A token's Q8_0 products, each at its
shape's rate in a chain, would take 8.28 ms (496 GB/s). That figure is held down by the small
and the 324-row matrices: a dispatch and its tail cost 2 to 3 us whatever the size, and 324
rows give 324 workgroups. Run alone by kind on the step's own buffers they take 8.33 ms, the
8.4 of record. Inside the step they took 10.1 to 10.8. That gap was not the memory: the next
section says what it was.

## The rewrites

Each rewrite replaces one kernel's text in `qwen4_kernels.rs` and nothing else. Each keeps every
sum in the order it had: `kbench rewrites` runs the kernel before (kept verbatim in kbench) and
the kernel after on random inputs, and every output word is the same in all of them. Each was
gated on the real model:
- `verify` with model-check-qwen.bin, --vram-gb 9: --still gives f6619eb5c28cdb77, --still
  --batch 46 gives f6619eb5c28cdb77, and without --still 17824bbef4fa73ec with 88 moved;
- for the attention and after it, the budget-of-8 file: --still and --batch 49 give
  0887f49479e0968f;
- all picks the same; cargo test, 63 passed.

### 1. The VRAM experts' Routed (main 301183b, from 7e12741): 1.6 ms before the picks

**What.** The cause of the products' lost speed, found by bisection (`KBENCH_ONLY`).

**What was ruled out.**
- An input just written by the kernel before: no effect (`kbench context`).
- The clock after the GPU had little to do: no effect (`kbench ramp`).
- The IQ4_NL levels as a constant array: moving them to workgroup memory slowed the VRAM
  experts by 0.6 ms and sped the hc products by 0.27.

**What it was.** Only the VRAM experts' kernels before a product slowed it: linear in went from
3.13 to 3.94 ms. `per_position` copied each position's 112-byte Routed into a
`var<private> p: Routed`, which the kernels index at run time. That private copy most likely
lands in scratch memory, and it cost the experts' kernels and then the next layer's large reads.

**The fix.** Read the fields from the storage array where they are used. It replaces
`per_position`'s body: the private `p`, the copy `p = routeds[at]`, and the uses `p.n`,
`p.slot[`, `p.weight[`.

| on kbench | before | after |
|---|---|---|
| VRAM experts gate/up | 2.03 ms | 1.13 |
| VRAM experts down | 1.21 ms | 0.69 |
| linear in | 4.05 ms | 3.24 |
| up to the picks | 15.67 ms | 14.09 |

On the real engine (code.bin then 100 tokens never waiting, --ram-gb 24, two builds in one job):

| | before | after |
|---|---|---|
| up to the picks | 14.87 ms | 13.27 |
| shared and VRAM experts | 4.63 ms | 2.94 |
| a VRAM expert | 8.0 us | 5.6 |
| written | 32.28 tok/s | 34.89 |

Bits: act and mix are the same in every word. In the step, a product now runs within 0.1 to
0.3 ms of its time alone.

### 2. The attention (main 40c1df9, from 47acf4d): 2.0 to 2.7 ms before the picks

**What.** ATTEND gave each (head, position) a workgroup that computed each score three times
over (for the maximum, the sum and the numerators). A thread then waited on each value before
it asked for the next.

**The fix.**
- Each score is kept in workgroup memory (an override-sized array, 8 KB at the file's budget)
  by the thread that reads it again.
- Each numerator's place in the context is staged beside it.
- A thread loads eight values before it adds them, in its old order.
- Same grid, same bindings; steps and batches both use it. It replaces ATTEND's phase loops
  (top, sum, numerators and values) and adds `whence`, `MOST` and `kept`.

**The numbers.**

| attend alone, kbench | before | after |
|---|---|---|
| position 2,000 | 2.77 ms | 0.79 |
| 10,065 | 3.61 ms | 0.90 |
| 17,000 | 3.64 ms | 0.89 |

On the real engine (wiki-tokens.bin, 2,743 tokens, then 100 written in the sparse attention):
up to the picks 15.14 → 12.57 ms, the same 100 tokens, and the prompt 168.6 → 170.8 tok/s.

**Bits.** The same in every word, dense, sparse and across the budget's edge, runs of 1 to 12.

Tried on the way:
- Two kernels, the scores into a buffer by a kernel of their own (rewrites::attend_scores,
  attend_split): the same bits and no faster than the one kernel, so not kept.
- 16 or 32 values ahead: slower (0.71 and 1.22 ms for 0.54).

### 3. The router's picks (main bf43535, from 3e8ace9): 0.9 ms before the picks

**What.** PICK ranked each of 512 experts against all others in its one workgroup:
512 x 512 comparisons, 23 of its 28 us (timed by cutting the ranking out: `KBENCH_PICK=rank`).

**The fix.** A bitonic sort of the 512 places in workgroup memory gives the same order (logits
down, ties to the lower number). The table of VRAM slots is also read by all threads at the
start, worth 1 us. It replaces the ranking loop and the two `order[rank]` writes, and turns
`slots[e]` into `slot_of[e]`.

| | before | after |
|---|---|---|
| the picks alone, kbench | 1.375 ms | 0.472 |
| up to the picks, real engine (same run as the attention's) | 12.57 ms | 11.69 |

**Bits.** picked and Routed are the same exact and under masks (stand-in rules 0, 1, 2, with 0 or
1 waited for, tied logits). Never waiting, the KEYHOLE_TRACE of code.bin plus 60 tokens with
--vram-gb 7 --no-wait 0 is the same in all 2,989 lines, before and after.

Tried: the first thread's list of picks in workgroup memory instead of a private array: no
change.

### 4. The indexer's select (main bf43535, from e15d285): 0.2 to 0.3 ms before the picks, growing with the context

**What.** IDX_SELECT found the BUDGET-th best block score by halving on its bits: 31 rounds,
each a count and a sum over the workgroup.

**The fix.** A radix select: 4 rounds of an 8-bit histogram in workgroup memory and a suffix
sum over its 256 bins. It finds the same threshold, so the same blocks in the same order. It
replaces the halving loop and adds `hist` and `digit`.

| the select alone, kbench | before | after |
|---|---|---|
| position 5,000 | 0.52 ms | 0.34 |
| 10,065 | 0.81 ms | 0.57 |
| 17,000 | 1.20 ms | 0.87 |

Real engine at 2,800 positions (only 700 blocks): 11.69 → 11.58 ms.

**Bits.** The chosen blocks are the same at 2,051 to 16,996 positions, with scores spread and
with most scores 0 (ties).

Most of what is left is the scores of every block, all in the one workgroup of a position. With
no rounds at all the kernel takes 0.49 ms at 10,065. Loading each block's key whole before the
products gained nothing (0.58 ms).

### 5. A short run's second position (main 77d4b7f, built in the forward pass from this recipe)

**What.** `kbench step 2000 COUNT`, runs of 1 and 2 positions: the second position adds 8.0
ms, of which the products are 7.6:
- hc up: 0.53 → 1.98 and 0.42 → 2.01 ms
- hc down: 0.82 → 1.71 and 0.68 → 1.37
- linear out: 1.45 → 2.12
- shared down: 0.33 → 0.89

qwen4.rs's `dispatch` sends any count above 1 to the batch kernel, 8 rows by 8 positions a
workgroup. For 2 positions it computes 8, with an eighth of the step's workgroups.

**The fix.** qwen4_kernels.rs's PRODUCT with one row and 8 positions, `source(1, k::TB)`, on
the step's grid. It gives every word of y as the step kernel and the batch kernel do
(`kbench rewrites products`: Q8_0, IQ4_NL and bf16 in the step's shapes, 2, 5 and 8
positions). kbench, the step as qwen4.rs submits it, `KBENCH_SHORT=0` (the batch kernel) against the new default:

| positions | up to the picks, now | with the fix |
|---|---|---|
| 1 | 12.16 ms | 12.17 |
| 2 | 19.13 | 14.61 |
| 4 | 19.91 | 15.70 |
| 8 | 22.28 | 19.61 |

It is a third pipeline in `product()` and a branch in `dispatch()` (qwen4.rs). With main's other
kernels the same runs now take 11.25, 13.68, 14.81 and 18.75 ms (below).

## What is left, and where (at 10,065 positions, after the four rewrites)

Each kernel's cost inside the step is taken as what leaving it out takes off (`kbench kinds
10065`; these sum to the step, 15.37 ms in one pass). Up to the picks that is 11.75 ms, where the
engine's way gives 11.92 with its copies and command buffers. The floor of the same bytes at
540 GB/s is 7.3 ms. **About 4.5 ms is above it:**

| above the floor, ms a token | |
|---|---|
| hc down and up, the four narrow products (the forward pass's) | 1.13 |
| the attention's attend | 0.69 |
| the indexer's select (0.33 at 5,000, 0.83 at 17,000) | 0.51 |
| the delta rule | 0.48 |
| the two write-backs with their norms (after_mixer, after_moe: 4 workgroups each) | 0.64 |
| the router's picks | 0.43 |
| linear out | 0.22 |
| lowrank, combine, conv, n-gram, indexer prep and pool, first | 0.25 |
| router, linear in, attention in and out | 0.11 |

Roughly 0.7 ms of all this is the 1.1 us each of the some 650 dispatches cost by themselves.
**The vein is nearly mined out within qwen4_kernels.rs alone.**
- Every remaining kernel there is 0.7 ms or less above its floor.
- The two largest of those (attend, select) are each one workgroup per head or per position.
  They need more workgroups, which means a new grid or buffer in qwen4.rs.
- The narrow products are the forward pass's.
- Getting everything to its floor would give about 4.5 ms of a 34 ms token. Realistically,
  without touching qwen4.rs, 1 to 1.5 ms is left.

**The GPU is now a third of a written token.** On the real engine at 2,800 positions, never
waiting, the GPU's clock per token reads: up to the picks 11.6 ms, the shared and VRAM
experts 2.1, the output 1.25, and idle until the CPU's sums 19.0. The CPU's experts are the
larger part: 48% of the picks are RAM's in the real sessions.

## What I saw and left alone, with its numbers

- **The big products inside the step against alone, after `per_position`: 2% is left of the
  25%.** At 2,000 the Q8_0 products take 8.63 ms in the step (476 GB/s) against 8.35 alone
  (492) and a floor of 7.61. Every product with its IQ4_NL and bf16 kin takes 11.66 in the
  step against 11.43 alone. The rest of it, linear out 1.34 against 1.17 and linear in 3.05
  against 2.96, is the 2 to 3 us that a dispatch and its tail cost whatever the size.
- **The small kernels: about 1.1 ms in the step, not 2.** The 2 ms is the timestamped figure,
  each kernel paying 1 to 1.6 us for its own pass and timestamp. The kernels counted are
  lowrank, combine, conv, swiglu, the two write-backs with their norms, the attention's and
  the indexer's preps and pool, the n-gram's, and first. Together they take 1.58 ms
  timestamped, 1.07 in the step and 0.71 alone. Two thirds of it is the two write-backs
  (after_mixer, after_moe: 0.33 ms each in the step, 4 workgroups of 256 a kernel, each walking
  its stream twice around a sum over the workgroup). The rest is dispatches: a dependent
  dispatch costs 1.1 us by itself, so fusing everything small would save some 0.3 to 0.5 ms,
  and it needs qwen4.rs's jobs.
- **A new command buffer a layer.** With the CPU's part taking no time it is 2.45 ms a token:
  the GPU waits for the CPU to encode and submit. When the CPU is slower, as in every written
  token here, it costs 13 to 23 us a layer beside the CPU's own work, 0.6 to 1.1 ms a token.
  That is gpu.rs and qwen4.rs.
- **The narrow products, left to the forward pass.** hc_attn_down, hc_attn_up,
  hc_ffn_down and hc_ffn_up take 2.08 to 2.10 ms of a token in the step (timestamped 2.45),
  against a floor of 0.95: 1.13 above. The 324-row ones run at 207 and 133 GB/s with one
  workgroup a row, 324 of them. In a run of 2 positions they are 1.6 of the second position's
  2.4 ms: 0.82 → 1.17, 0.53 → 0.97, 0.68 → 0.93, 0.42 → 0.99 (`kbench step 2000 2 10`). The
  short run's kernel computes 8 positions for 2, and on rows of 320 the arithmetic shows.
- **Short runs on main (77d4b7f)**, kbench up to the picks:

  | positions | up to the picks |
  |---|---|
  | 1 | 11.25 ms |
  | 2 | 13.68 |
  | 4 | 14.81 |
  | 8 | 18.75 |

  From 1 position to 8 the largest growths are the VRAM experts (1.13 → 3.66 and 0.70 →
  2.34 ms: each position reads its own experts, even when its neighbours picked the same),
  the delta rule (0.55 → 2.55: the positions walked in order in one workgroup a head) and the
  attention (0.79 → 1.86).

## For the second pass over the kernels

**Where I would look next**, in order of ms before the picks at a real session's 5,000 to 17,000
positions:
1. **The narrow products** (1.1 ms; more in short runs). These are planned in the forward
   pass. A 324-row product needs more than one workgroup a row; a sum split over workgroups
   keeps its bits if each thread's partial stays as it is and the tree is done in its order
   in a second step.
2. **attend** (0.69 ms at 10,065). One workgroup per head is now only 24 workgroups. A head's 64
   value columns could go to 4 workgroups, each holding the head's scores (8 KB) and folding
   them in ATTEND's tree order. That keeps the bits, but it needs the grid in qwen4.rs
   ([HEADS x 4, count]).
3. **select** (0.51 ms at 10,065, 0.83 at 17,000, growing with the context). Most of it is the
   scores of every block, computed in one workgroup a position (0.49 ms with the search cut
   out). Scores computed by many workgroups into a buffer, for runs of up to 8, then the search
   in one workgroup, keep the bits (each block's score is one thread's, as now). They need a
   buffer and a dispatch in qwen4.rs.
4. **The delta rule** (0.5 ms, uncertain to 0.2), its state loaded ahead in the two walks. Then
   the two write-backs (0.64 ms together), then the picks' first-thread part (some 4.6 us a call,
   timed with `KBENCH_PICK=serial`: about 0.2 ms a token).
5. **Short runs, for the head:** a short run's VRAM experts by expert, as a long batch's are
   (`experts_many`), so that positions sharing an expert read it once.

**What I believe is not worth looking at:**
- **The large Q8_0 products.** They are within 1 to 3% of their floor in the step (linear in
  3.03 to 3.05 ms for a floor of 2.99, attention in 0.81, logits 1.21 to 1.23 for 1.25). Rows
  per workgroup (1, 2, 4, 8), workgroups of 64 to 256 threads, and an input just written by the
  kernel before all gave the same speed.
- **The memory.** No read pattern beats 566 to 568 GB/s, a grid stride with one load in flight
  a thread.
- **The VRAM experts.** 0.24 ms above their floor together, and they run beside the CPU's
  experts: off the written token's critical path whenever RAM's picks take longer.
- **The output's logits** (558 GB/s), the router (0.07 above), the n-gram's kernels.

## What was tried and did not help

| tried | what it gave |
|---|---|
| IQ4_NL levels in workgroup memory (`KBENCH_NL=shared`) | hc products 0.27 ms faster, VRAM experts 0.6 slower: not kept |
| A step's products with 2, 4 or 8 rows a workgroup (PERIOD apart), or 2 or 4 rows a workgroup of 128 or 256 threads (rewrites::q8_wide) | the same bits, the same speed alone and in context (80.7 to 84.8 us for 82 to 83) |
| The attention as two kernels | the same as one, more dispatches |
| The attention with 16 or 32 values ahead | slower |
| The picks' slot table read up front | 1 us a call |
| The picks' list in workgroup memory | nothing |
| The select's keys loaded whole before the products | nothing |

## Repeating the two most important rows (one short rig job each)

```
# 1. All four rewrites off and on, on the step as qwen4.rs submits it (some 40 s with the build):
bash $MAIN/rig.sh NAME 120 bash -c "cargo build --release --offline --manifest-path engine/Cargo.toml --bin kbench && \
  for p in 2000 10065 17000; do KBENCH_ROUTED=old KBENCH_ATTEND=old KBENCH_PICK=old KBENCH_SELECT=old $K engine \$p 1 10; $K engine \$p 1 10; done"
#    expect, up to the picks: 15.71 / 11.25, 17.51 / 11.93, 17.94 / 12.21 ms

# 2. Every rewrite's bits against the kernel it replaced (some 20 s):
bash $MAIN/rig.sh NAME 120 $K rewrites                # ends "the same bits"
```

On the real engine, a run's KEYHOLE_TIMES=1 line "the layers up to their picks" is the number
to read: main before 301183b against a build of this branch, `run MFLASH WARMQ
C/qwen-engine/wiki-tokens.bin --tokens 100 --ctx 32768 --ram-gb 24 --no-wait 0`, about 42 s each.

## Not done

- The attention split over more workgroups (its d across 4), and the select's scores over more
  workgroups: each needs a grid or a buffer in qwen4.rs.
- The two write-backs and norms with more parallelism, the delta rule with loads ahead, the
  picks' first-thread part spread over threads: each is worth 0.1 to 0.3 ms and was not tried.
- The command buffer a layer: it is 0.6 to 1.1 ms a token beside the CPU's part (gpu.rs and
  qwen4.rs).
- No control was run. The gates were run on each build here, the
  first two twice.

# The second pass

A second study of 2026-11-26, in this
order: the CPU's experts to their floor; what a token that never waits still
waits for; the GPU's side again as a pass of its own, with the first pass's floor and its
"nearly mined out" checked; then a context of up to 131,072 positions
and what a size costs, and what a token spends in no layer. Outputs are in
`results/cache/qwen-kernels/` (c* the CPU, d* its two rewrites, e* and t* the wait rule, g* the
GPU, h* the context, the last pieces and the measurements around them).

**In short:**
- **The CPU's experts are at their floor**: RAM gives 63 GB/s to whatever reads it (the core
  die's link), an expert cannot take less than 44.0 us, and the engine takes 44.6 to 45.0 with
  23 to 24 us a call (it took 45.6 and 34).
- **The GPU's layers up to their picks: 11.8 to 10.4 ms** at 10,065 positions by four rewrites
  that keep the bits; 3.1 ms are left above the memory's floor, no kernel holding more than
  0.5 of it. A third pass over the kernels is not worth the time.
- **The context's cap is gone**: 65,536, 98,304 and 131,072 positions load and run. A position
  cost 58 KB of VRAM and costs 52 with the indexer's raw keys in a ring (893 experts in VRAM
  for 605 at 131,072); 100 experts in VRAM are 0.35 ms a token, a full context adds 0.015 ms
  for every 1,000 positions. With the pass's last pieces the code reply is written at 43.2
  tok/s at a context of 32,768 and 34.1 at 131,072 (39.2 and 30.5 before them).
- **Behind a switch, off by default** (`KEYHOLE_KV16`): the attention's keys and values in 16
  bits. 2,068 experts for 893 and 41.3 tok/s for 34.1 at 131,072, nothing that shows at
  32,768, for a KL of 4 to 5e-3 from exact. A choice, not a default.
- **What is larger than any kernel left**, each with its number below: a token's n-gram rows
  read before its first layer (1.64 ms; read while that layer runs they cost 0.36, and the
  code reply is written at 41.3 tok/s for 39.3); what VRAM holds when a reply starts (a session's
  replies find 56 to 59% of their picks there and write 32 to 33 tok/s, the short reply 68%
  and 39); a prompt's tail read as a batch (0.7 to 1.5 s a request; a piece under 256
  positions now trades no experts, which takes 0.3 to 0.8 s of it); RAM that the GPU can
  read by itself beside the CPU (20 GB/s more: what it would take, and what speaks against
  it, is under "What a token spends in no layer").

## The RAM's rate: 63 GB/s, whatever reads it

`kbench ram [GB]` (cpu.rs): 4 GB locked, laid out as the store lays experts out; plain reads of
64 bytes a load, GB/s, best of 5 (`c1-ram.txt`).

| threads | as Windows places them | a core each | prefetched 512 bytes ahead | 2,048 | 4,096 |
|---|---|---|---|---|---|
| 1 | 52.3 | 51.2 | 45.7 | 42.0 | 44.0 |
| 2 | 62.7 | 62.4 | 61.4 | 60.7 | 61.1 |
| 4 | 62.7 | 63.0 | 62.7 | 62.7 | 62.6 |
| 8 | 63.2 | 62.7 | 62.8 | 62.8 | 63.1 |
| 12 | 63.1 | 62.8 | 63.1 | 62.7 | 63.1 |
| 16 | 62.8 | 63.0 | 63.2 | 62.8 | 62.7 |

- **One stream or scattered blocks: the same.** Every expert once in a random order, cut into
  runs that the threads take in turn: 62.1 to 63.1 GB/s for runs of 16 KB to a whole matrix
  (921,600 bytes), 58.0 to 61.8 for runs of 4 KB. Shared out as `cpu::experts` shares a call
  of five experts: 62.4 to 62.9 from 8 threads on (44.0 to 44.3 us an expert), 61.5 with 6.
- **From the cache the same loop reads 545 to 639 GB/s**, so the loop is not what is slow.
- **20 GB of experts or 4: the same** (`c8-pool-20gb.txt`, `c8-pool-4gb.txt`).
- **Why 63 and not the 96 GB/s that DDR5-6000 on two channels carries: not the fabric clock.**
  This processor has one core die, and a core die's link to the memory controller's die carries
  32 bytes of reads a cycle of the fabric clock: 64 GB/s at 2 GHz. That is a public measurement,
  not AMD's documentation (Chips and Cheese, "Pushing AMD's Infinity Fabric to its Limits":
  64.29 GB/s from one core die of a 7950X3D on DDR5-5600, and the ISSCC paper it cites), and
  62.5 to 63.2 was 98 to 99% of it. But with the fabric clock raised from 2,000 to 2,133 MHz
  (2,129.2 read in HWiNFO; the memory at 6,000 MT/s both times), the same loop read 61 to 63 GB/s
  from 4 threads on, and the engine's CPU took 45.2 us an expert against 45.7, where the link's
  limit would have given 42.9. What holds the rate at 63 is not known yet.

**So an expert, 2,764,800 bytes, cannot take less than 44.0 us from RAM** (62.8 GB/s), by any
kernel, on any number of threads, pinned or not, prefetched or not. (On 2026-12-04 the same
layout read 66.9 GB/s, 41.3 us an expert, all day: "Whether the rate drifts in a sitting", below.)

**Large pages** (not tried, as asked): they would matter by less than 2%. The reads already
run at the same 63 GB/s with 4 KB pages, the rate is the same over 4 GB and 20 GB, and scattered
runs of 16 KB cost nothing against one stream.

### Whether the rate drifts in a sitting, and the drive's share of it (2026-12-04)

**In a real session it did, by a step.** A real session of Claude Code on the engine (the default
mode with the head and the rank-32 Swift-1.5 adapter, 25 requests, 22 minutes of the engine's
time, `python -I lab/logparts.py --replies LOG`, which prints a line a reply): the CPU's
milliseconds for the experts that were there in a pass of four positions, over the reply's share of
picks from RAM (ms a pass if every pick were RAM's), were about 80 for the first 11 minutes and
about 85.5 after, from the reply in which a shed history was read again (17,690 tokens in 108 s)
to the end. At the same share of RAM (36 to 50%, the replies of a thousand passes or more):
80.2 (msg 2 to 8, 9,234 passes) against 85.4 (msg 10, 14 and 19, 5,064 passes), +6.4%. The
engine's own fit of us an expert is printed as a running figure; its differences between requests
give roughly 45.5 until then and 49 to 50.5 after. The session's thirds by tokens, which mix in the share, were 8.15, 8.91 and 10.81 ms a
token. In the same replies the GPU's layers up to their picks went from 25.9 to 28.9 ms a pass
(+11%) at contexts of 15k to 30k (19.8k to 36k had cost 26.0 before), and the output only from 1.40 to
1.45: that part is not explained. Two sessions of 2026-11-30 (`code-headon.log`, `code-evening.log`)
show no such step: 81 to 88 and 83.1, 83.8, 83.8 by thirds.

**Over 33 minutes of kbench, no drift.** `kbench drift 166 4 10 0` (engine/src/bin/kbench/cpu.rs):
every expert of 4 GB read once as `cpu::experts` shares a call of 5 out, and computed by the
kernel, on 16 threads a core each first, again and again, a line every 10 s; jobs of 3 minutes
back to back from 07:33 to 08:06, with `typeperf` logging the processors' clock every 2 s and every
process's CPU seconds taken before and after each job. Means of a job's 17 windows:

| job | what else | plain read, best (median), GB/s | kernel, best (median), us an expert |
|---|---|---|---|
| 1, 07:33 | nothing | 66.3 (65.1) | 41.6 (42.4) |
| 2, 07:39 | nothing | 66.6 (65.8) | 41.4 (41.9) |
| 3, 07:44 | nothing | 66.6 (65.2) | 41.5 (42.4) |
| 4 to 6, 07:47 to 08:02 | the GPU busy: `kbench step 2000 4 N` beside it, to the job's end | 65.0 to 65.9 (62.9 to 63.6) | 42.0 to 42.5 (43.3 to 44.3) |
| 7, 08:03 | nothing, just after the GPU's | 66.8 (66.2) | 41.3 (41.7) |

The processors' "% Processor Performance" stayed at 108 to 113 (about 4.6 GHz) in every job. What
else ran: the Claude Code client 7 to 18 CPU seconds a job of 3 minutes (4 to 10% of a core), Task
Manager 6 to 12 s, the board's RGB tool 3.5 to 5.5 s; nothing else above 3 s. With the GPU busy
the CPU loses about 2% (the step's submitting thread takes a core), and gets it back at once
after. So reading at the bus's rate for half an hour, with the GPU busy beside it for 15 minutes,
does not slow the RAM: heat from that load, the guess of DDR5 refreshing twice as often above 85
°C included, did not show. The temperatures themselves were not read: HWiNFO64 (8.54) asks for an
administrator at its start (its manifest says requireAdministrator), and this PC has no thermal zone
counters for `typeperf`.

**The drive's reads take their bytes out of the same rate.** `ssdprobe $MFLASH --ram-gb 2 --secs
50 raw8` (8 reads in flight, 5.2 to 6.0 GB/s into RAM) started 50 s into a `kbench drift`:

| kbench drift's threads | drive idle: read, kernel | drive at 5.2 to 6.0 GB/s: read, kernel |
|---|---|---|
| 16, a core each first | 66.6 GB/s, 41.5 us | 61.2 to 61.6 GB/s, 44.8 to 45.0 us |
| 8, a core each (the drive's threads on the cores' second threads) | 66.9 GB/s, 41.4 us | 62.1 GB/s, 44.2 us |

The CPU loses about 4.8 GB/s for the drive's 5.3 to 6 and gets it back when the drive stops,
with the same loss on 8 threads as on 16: the bus, not the processors. An expert costs 7 to 8% more
while the drive reads at its rate.

**And the drive reads at its rate while the engine writes.** `$E run $MFLASH $WARMQ
$C/qwen-engine/code.bin --tokens 600 --ctx 32768 --no-wait 0 --head MTP` with the adapter
(`KEYHOLE_TIMES=1`), `typeperf "\PhysicalDisk(_Total)\Disk Read Bytes/sec"` every second beside it:
the drive read 4.0 to 6.0 GB/s (5.0 on average) through the whole reply, the experts it read behind
the tokens (the never-waiting mode's reads of what the router wanted and RAM lacked, 44.3 picks a
token), and the CPU took 45.2 us an expert. The same with `--wanted 0` (nothing read behind the
token): the drive went quiet 7 s into the reply (0.1 to 0.5 GB/s after), 43.2 us an expert, 65.6
tok/s against 62.4, but 66.6 picks a token wanted and not held against 44.3 (one pair, not
alternated; `--wanted 0` is a diagnosis, not a setting). So the drive's reads behind the token
explain most of the engine's 45 us against kbench's 41.5 on an idle drive. Whether they also made
the session's step is likely but not shown: its log does not count the drive's bytes a reply.
What points that way, over the replies of 3,000 tokens or more: those after the step stood in for
5.1% of their picks against 4.0% before (by tokens), and the CPU waited 2.28 ms a pass for reads
against 1.73 (by passes).

**The rate of the day.** The same layout read 66.3 to 66.9 GB/s (41.3 to 41.7 us an expert) all
through 2026-12-04, against 60.4 to 62.9 on 2026-11-26 (`c1-ram.txt`, 16 threads a core each: 60.4)
and 61 to 63 on 2026-11-30. What changed between is not known (the BIOS's settings were not read).

## The CPU's experts against it

**The kernel in the cache** (`kbench kernel`, one thread, ns a block of 32 weights, `c2-kernel.txt`):

| kernel | 32 rows of 2,560 | 128 rows of 640 |
|---|---|---|
| mxfp4.rs's gemv, as it was | 1.79 | 1.79 |
| the block's scale by the processor's fp16 conversion | 1.45 | 1.56 |
| the 4-bit codes' levels by a float lookup | 1.54 | 1.53 |
| both (main 0402b8e) | **1.25** | 1.30 |
| both, 2 or 4 runs of rows at once | 1.25 | 1.28 |
| both, prefetched 512 to 4,096 bytes ahead | 1.26 to 1.28 | 1.30 to 1.36 |

Two threads on the two logical processors of one core take 3.56 ns a block each, on two cores
1.68: a core's second thread adds nothing to this kernel.

**From RAM the kernel is not what bounds an expert** (1,440 experts in a random order, 5 a
call, us an expert at best): 44.5 as it was and 44.1 with both changes on 8 threads, 44.1 and
44.0 on 16; on 6 threads 49.1 and 44.6. The rewrite reaches the bus's rate with two cores fewer
and leaves the rate where it was.

**A call's fixed cost was the pool's wake-ups** (`kbench pool`, `kbench experts MODEL`: the
engine's own `cpu::experts_many` on the real store, the caller spinning 250 us between two
calls as the GPU's part of a layer does; `c8-*`, `c9-experts.txt`, `c11-experts.txt`):

| the pool's workers | a call, us | an expert | waking them costs the caller | the last one is back after |
|---|---|---|---|---|
| sleep at once (as it was) | 12 to 28 | 42.8 to 47.4 | 17 to 21 | 21 to 30 |
| look for the next call for 400 to 2,000 us | 0 to 19 | 43.0 to 46.1 | 0.1 to 0.2 | 0.8 |

On the real engine every worker looking made the token slower: 37.4 to 37.5 tok/s for 38.1 to
38.2. The caller's own work between two calls slowed (encoding 4.3 to 4.4 ms a token for 3.7,
waiting for reads 1.4 to 1.5 for 1.1). Three workers looking for 1 ms and the rest asleep
keep the call's gain without that (main 0402b8e). Also tried there, each slower or no faster:
workers pinned to cores (31.0 tok/s), 8 threads (a call 19 us, an expert 45.7), 4 or 6 looking.

**On the real engine** (the code reply, 200 tokens never waiting, `--ram-gb 24 --vram-gb 6.5`:
the hot set pinned at 6.5 GB so that runs compare; the builds in turn in one job; `d2-ab4.txt`,
`d6-look.txt`):

| | main 655c3a7 | the kernel | the kernel and the pool |
|---|---|---|---|
| the experts that are there, ms a token | 8.81 | 8.51 to 8.55 | 8.21 to 8.25 |
| the fit: us a call and us an expert | 34 and 45.6 | 32 and 44.3 to 44.5 | 23 to 24 and 44.6 to 45.0 |

The prompt of 1,354 tokens went from 153.3 and 153.5 tok/s to 155.6 and 159.6; gpt-oss-20b
with every expert on the CPU from 39.84 to 40.10 tok/s. Bits: `kbench bits` (the old kernel
kept verbatim, both packings, special scales) and every gate.

**The CPU's experts are at their floor, and this is the proof:** the bus gives 44.0 us an
expert, the engine takes 44.6 to 45.0 with the hot set pinned, and no kernel, thread count or
read pattern moved the bus's rate. What a call still costs beside its experts is 23 to 24 us:
the three lookers' hand-over and the last tasks' tails.

**What contradicts the numbers this study began from:**
- "71 us a call and 48.6 us an expert": I measured 34 to 37 us a call and 45.6 to 47.5 us an
  expert on main 655c3a7 (`c4-inst-run.txt`, `d2-ab4.txt`). The call was mostly the eleven
  wake-ups, which cost the caller 17 to 21 us by themselves.
- An expert's cost moves with the run by 1 to 3 us above the bus's 44.0: 44.3 to 45.0 on the
  code reply with 6.5 GB of experts in VRAM, 45.9 to 47.5 with other budgets and in the
  instrumented run (`c4-inst-run.txt`, `c7-*`). In one A/B with the reads of admitted and
  returning experts switched off, an expert cost about 3 us less (`c10-ab-noreads.txt`): what
  the drive delivers is written into RAM over the same bus. It was not taken apart further.
- In a real session the kernel was never the CPU side's largest part. Under the default
  rule a written token waits 4.9 to 5.1 ms for reads and spends 1.1 to 1.2 ms on the experts
  read meanwhile, their sum and the event, beside 11.6 to 11.8 ms on the experts that are
  there (`e2-sessions.txt`). The next section is about that wait.

**Tried on the CPU's side and not kept or not built, with its number:**

| tried | what it gave |
|---|---|
| software prefetch 512 to 4,096 bytes ahead, in the plain read and in the kernel | nothing from 2 threads on; one thread loses 11 to 18% |
| a thread a core (pinned), in the benchmarks and in the engine | the bus's rate unchanged; the engine 31.0 tok/s for 38.6 |
| 2 or 4 runs of rows at once in the kernel | 1.25 ns a block for 1.25 in the cache, 43.9 to 44.4 us an expert from RAM |
| every worker looking for the next call | a call 9 to 25 us, the token slower (above) |
| waking the workers 30 to 100 us before a call (`kbench pool`) | a call 11 to 20 us, no better than looking; and it needs to know when the picks come |
| 8 or 16 threads for 12 | 8: a call 19 us, an expert 45.7; 16: the wake-ups cost the caller 26 us |
| experts the next layer is guessed to pick, staged in the processor's cache during the GPU's part | not built: guesses from the tokens before cover 21 to 51% of the CPU's picks (`c6-picks.txt`, `picks.py`), and the cache holds 96 MB, 34 experts |

### The processor's cache as a tier, measured again (2026-11-26)

The Dead list's verdict ("the arithmetic on bytes that are in the cache takes about 50 us too", at
most 0.9 ms a token) was measured in the engine before this pass's kernel; how is recorded nowhere
else. Measured again with `kbench cached MODEL 8 200 [mixed]`: the engine's own `cpu::experts_many`
and pool on 8 GB of the model's experts, the caller spinning 200 us before each call as it does
while the GPU computes a layer up to its picks. Then `python -I lab/qcache.py C` on one thread, no
rig. The outputs are in `results/cache/qwen-cache/` (not shipped) (`run.sh a1` and `a2`,
`b3-guesses.txt`).

| an expert, us: the fit over calls of 1 to 6, three runs | |
|---|---|
| from RAM | 42.9 to 46.2 (the engine's own clock: 44.6 to 45.0) |
| the same group again, 200 us later | 22.6 to 24.4 |
| a fresh group read first by 1, 2 or 4 other threads | 24.0 to 26.8 |

- **The reason for the old verdict is gone.** In the cache an expert takes 23 to 27 us, where
  it took about 50. The call's fixed part is larger there: 19 to 26 us, against 6 to 15 from RAM
  in the same runs.
- **What a guessed expert saves inside a call** (`mixed`: fresh groups of n, of which the first h
  were read first by two threads that sleep between pulls): 13.5 to 20.9 us at n = 2 to 5, about
  16.5 at the code reply's 2 to 3 a layer. An expert the guess missed costs the call nothing more.
- **The ceiling, a perfect guess.** The code reply reads about 133 experts a token from RAM
  (7.05 ms at 22 us a call and 45.0 an expert: the third pass's `b1-own.txt`); at 13.5 to 20.9 us
  each, that is 1.8 to 2.8 ms a token. With both switches it reads about 99 (`g2-last.txt`): 1.3 to 2.1.
- **The window.** The GPU computes a layer up to its picks in 208 us (175 with both switches). On
  the CPU's clock the pool waits 245 us (223) from its last event to the next picks, and the caller
  encodes the next layer (83 us) in that time. Two sleeping threads read one expert in 60 to 65 us
  with their wake-up and four in 217 to 222 (as a rate: 2 threads 53 to 56 GB/s, 4 threads 59 to 62).
  **So four experts a layer**, or three in the GPU's 208 us with two threads. Meanwhile the bus
  carries only the drive's writes. Whether pulling slows the caller's encoding was not measured. The
  nearest number is the second pass's: three threads spinning cost it 0.1 ms a token, eleven cost 0.6.
- **The guess**: the share of the CPU's picks named, with 3, 4 or 5 experts read ahead a layer.
  Only experts outside VRAM are named.

| guess | 3 | 4 | 5 |
|---|---|---|---|
| the next layer's router on this layer's h', its best outside VRAM; VRAM serving 71.5 or 78.2% of the picks (the code reply's shares) | 40.0 to 44.1% | 48.0 to 51.4% | 54.4 to 56.2% |
| the same, VRAM as a load of 3,013 or 3,646 experts sets it | 32.9 to 38.7% | 41.2 to 47.1% | 48.4 to 54.1% |
| the same on h' plus the mean step between the layers, or with the token before's picks raised | no better | 44.6 to 49.8% | |
| the token before's CPU picks in the layer (the session) | 11.6% | 14.7% | 17.2% |
| the layer's experts last computed by the CPU (the session) | 12.1% | 15.6% | 18.9% |
| a table of the layer before's picks, counted as the session passes | 22.0% | 27.2% | 31.6% |

  The router's rows cover 95 tokens of prompt: the lab's two check files, the only records that
  hold h'. The session's rows cover the engine's own split of the picks (`c6-picks.txt`): 976
  written tokens, at 5 CPU picks a layer.
- **The best guess gives about 1.06 ms a token on the code reply** (133 experts × 48.5% × 16.5 us;
  0.87 to 1.35 across the spread of a hit's saving) **and 0.83 with both switches** (99 × 50.5%),
  before its costs. The costs: the next layer's router on the GPU every layer (2.6 MB, in the GPU's
  idle time), a second hand-off every layer, and two to four threads reading beside the caller and
  the drive. **By the bar set beforehand (a best guess under 1 ms: stop), dead by a thin margin.** It
  comes back with a guess that names 70% of the CPU's picks with four read a layer: 1.5 ms. The
  router one layer early finds 63% of all ten here. Trained predictors in the prior art reach 90 to
  97% on other models (ProMoE, Fate), and one would need training data from the lab's reference.
- **Prior art** (`docs/prior-art.md`, expert prefetching): no prefetch of RAM-resident experts
  into the processor's cache was found. Every prefetch seen moves experts toward the GPU.

## What a token that never waits still waits for

Never waiting, a layer's heaviest wanted expert is waited for if memory lacks it. In a
real session that wait is 4.9 to 5.1 ms of a written token of 34: the largest thing
on the CPU's side that is not at a floor. PICK's rule got a share (main 70f375e): of the
`--wait-heaviest N` heaviest wanted, those are waited for whose weight among the ten is at
least `--wait-share S`; the default is the rule as it was, to the bit (a trace of 2,989 lines
the same, `e4-trace.txt`; `kbench rewrites picks`).

The tables are in `results/qwen.md` (the record of them): against exact on 250 tokens
after each of three prompts no rule but "none" stands apart from the default, and the session
writes a fifth faster under the rules that wait 2 ms or less. **What decided against them is
what the model then does:** replies of a session's eight that ran to their 384 tokens without
a call, by run (`e2-session-*.txt`, `d9-*`, `c6-session.txt`):

| rule | ms of a token waited | replies cut, by run |
|---|---|---|
| the heaviest, always (the default) | 4.9 to 5.1 | 0, 0, 1, 1, 1 |
| any of the ten at least 0.12 | 6.5 | 1 |
| any at least 0.20 | 3.3 | 0 |
| any at least 0.16 | 2.2 | 3 |
| the heaviest if at least 0.16 | 1.3 to 1.6 | 5, 3 (and the run: 5) |
| any at least 0.25 | 1.2 | 4 |
| none | 0.5 to 0.7 | 2, 6 |

0 or 1 in all 7 runs of the rules that wait 3.3 ms or more, 2 to 6 in all 7 runs of those that
wait 2.2 ms or less. "The heaviest if at least 0.16", tried by hand, left
the model worse; it is out of the launchers, and the engine's flags stay. The task
yardstick under three rules was not run to its end: the one rule that kept the script on
course ("any at least 0.20") gained 3% in one session run, inside a session's spread. Its four
tasks sent under the default before the hand test were all solved (`t1-tasks-default.jsonl`:
2,879 tokens, 26.0 s a task).

**What a session run can and cannot show** (a steadier yardstick?):
- Two runs of one build under one rule wrote 1,053 and 1,218 tokens (and 1,302 an hour
  before): the replies part at the second request (82 tokens for 81) and go their own ways
  from there. The session's tok/s is then a mix of other replies, and thinking writes faster
  a token than calls.
- What repeats: the first request (98 tokens in every run of the default, 30.8 and 31.4
  tok/s) and the third (384 tokens in every run, 25.8 and 25.9); and the clocks, which
  `KEYHOLE_TIMES=1` now prints in a server before each prompt: the GPU's clock a token 31.41
  and 31.65 ms, the experts that are there 11.60 and 11.78, waiting for reads 5.11 and 4.92.
- So for a gain under 5%: the clocks on a reply with the hot set pinned, the builds in turn in
  one job; in a session, the third request and the clocks, not the session's tok/s.

## The GPU's side, a pass of its own

**What I checked of the first pass, myself:**
- **Its profile holds.** `kbench step 10065 1 10` on main as the first pass left it gives its
  table back kernel by kernel (`g3-step.txt`): linear in 3.25 ms, attend 0.90, select 0.57,
  hc_attn_down 0.82, the delta rule 0.55, the two write-backs 0.37 each; the step as qwen4.rs
  submits it 11.92 to 11.97 ms up to the picks, where it wrote 11.93.
- **Its floor holds.** Twelve distinct matrices of the linear layers' input one after another
  (`kbench narrow`): 44.8 MB in 84.0 us, 534 GB/s; the first pass had 547. 540 GB/s is what a
  product of ours gets from this memory, to 2%.
- **"Nearly mined out" does not hold.** Four rewrites that keep the bits took the layers up to
  their picks from 11.9 to 10.4 ms at 10,065 positions, an eighth, and the first two are inside
  qwen4_kernels.rs alone. And every one of those milliseconds is off a written token: a
  layer's picks must be out before the CPU can start its experts, so a layer's time is the
  GPU's up to the picks plus the longer of the CPU's experts and the GPU's own.

**How a kernel of few workgroups spends its time on this card** (what the trials below add up
to; a third look should start here):
- **A thread that waits for each load pays 30 to 100 ns a load, from a buffer or from
  workgroup memory alike.** The attention's score loop takes 94 ns a key (512 keys a thread in
  48 us). The choice's sums done by each thread's own loop over workgroup memory, 1,276 loads,
  cost 40 us a layer more than the barriers they replaced: 31 ns a load.
- **Asking for several loads before the first is used helps where a wave's 64 threads read
  few lines of memory** (a product's row: 20 to 9 us a matrix; the write-backs: halved), **and
  does nothing where each thread reads a line of its own** (the attention's keys in its one
  kernel: 8 ahead, nothing; its query in workgroup memory: nothing).
- **The card has 80 compute units, 5,120 lanes; the choice's one workgroup a position kept
  256 of them busy,** and what a kernel does one thing after another, more workgroups do side
  by side: its scores a thread a block, 2,516 threads at 10,065 positions, 0.94 ms to 0.46.
- A barrier costs some 30 ns (the choice with 70 fewer of them: 2.3 us a layer less), a
  dispatch after one it depends on 1.1 us (the first pass's figure), the hand-off's round
  trip 10 us (below).

**The rewrites, each one commit with the bits shown and the gates run:**

| rewrite | kbench, the step as qwen4.rs submits it, ms up to the picks at 10,065 | the bits |
|---|---|---|
| a step's Q8_0 and IQ4_NL products ask for four steps of a thread's walk ahead (main 54fe209, from 1b4fc6f) | 11.80 to 11.27 | `kbench rewrites products`, the step's logits, the gates |
| the two write-backs ask for five of a thread's ten elements at a time (same merge, from 0499562) | 11.27 to 10.90 | the step's logits against the kernels as they were, the gates |
| the indexer's scores in a kernel of their own, a thread a block, in a buffer | 10.99 to 10.65; at 17,000: 11.26 to 10.63 | `kbench rewrites select`, the step's logits, the gates |
| the attention's scores in a kernel of their own for a step and a short run, a thread a score | 10.59 and 10.60 to 10.38 and 10.35 | `kbench rewrites attention`, the step's logits, the gates |

On the real engine, the hot set pinned at 6.5 GB: the first two took the layers up to their
picks from 11.09 to 10.07 ms (the code reply); the third from 11.83 to 11.03 after a prompt of
16,458 tokens (`h7-long.txt`) and nothing before a context holds 2,051 positions (10.21 and
10.18 to 10.24 and 10.25: one more dispatch a layer); the fourth from 10.47 to 10.33 after a
prompt of 2,743 (`h13-c2-real.txt`). The third and the fourth work only past the indexer's
budget: before it the scores' blocks are too few to matter and the attention's keys lie one
after another.

**Tried on the GPU's side and not kept, with its number** (kbench at 10,065; "alone" is the
kernel timestamped by itself, ms a token):

| tried | what it gave |
|---|---|
| the delta rule's two walks down a column of the state asked for 8 rows at a time | 11.95 for 11.97: nothing (it is bound by its 226 MB a token), and the bits moved |
| the bf16 products (router, indexer) asking ahead | 10.90 for 10.90 |
| a layer's two passes as one | 10.83 for 10.90, inside the runs' spread |
| 2 or 8 steps ahead in the products, for 4 | the 324-row products 10.5 to 11.8 us a matrix for 9.4 |
| the attention's keys asked for 8 ahead in its one kernel; its query in workgroup memory | nothing (1.22 alone either way) |
| the attention's scores a key a workgroup, its dims shared by the twelve heads that read it | 0.43 alone for 0.46, and the attention's output moves by up to 2.6e-8: not the same sums |
| the attention's scores from operands staged in workgroup memory | 0.61 alone, slower, and the output moves by up to 9.5e-9 |
| the attention's keys and values read once by many threads just before it | the attention 1.22 to 0.88 alone, but the reading costs 0.48 |
| the attention run twice (what the card's cache is worth to it) | the second run 0.90 for 1.20: the cache is a quarter of it |
| the choice's sums over the workgroup by each thread's own loop | the choice 0.83 alone for 0.35 |
| the choice's sums by doubling with one barrier a step where it has two | 0.32 alone for 0.35, nothing in the step |
| the hand-off watched in RAM instead of by its event | the event is seen 0.3 us after the word it follows: nothing to gain |

## A context of up to 131,072 positions, and what a size costs

A larger context, to choose from. `open_with` refused more than 49,152
positions because the indexer's choice kept every block's score in workgroup memory, 12,288 of
them. With the scores in a buffer (the third rewrite above) nothing caps the context but VRAM:
`--ctx 65536`, `98304` and `131072` load and run.

**What a size takes at load, and a written token at a short context** (the launcher's flags,
`--ram-gb 24 --no-wait 0` and batches of up to 1,024 as `engine serve` takes them; the code
prompt of 1,354 tokens, then 60 tokens written; `KEYHOLE_TIMES=1`; one run each, `h8-short.txt`):

| `--ctx` | experts in VRAM | the prompt, tok/s | written, tok/s | a token on the GPU's clock, ms | the CPU's experts that are there, ms | written picks VRAM holds | picks stood in for |
|---|---|---|---|---|---|---|---|
| 32,768 | 2,671 | 104.9 | 39.2 | 23.45 | 9.19 | 68.2% | 5.2% |
| 49,152 | 2,300 | 111.1 | 38.6 | 23.81 | 9.64 | 64.5% | 5.6% |
| 65,536 | 2,002 | 107.1 | 36.2 | 25.52 | 11.23 | 61.7% | 5.9% |
| 98,304 | 1,289 | 97.1 | 32.9 | 27.56 | 13.23 | 51.2% | 6.6% |
| 131,072 | 605 | 97.2 | 30.5 | 30.70 | 16.61 | 34.3% | 7.5% |

- **A position costs 58.1 KB of VRAM, and 16,384 of them the room of 344 experts** (2,066
  experts over the 98,304 positions between the first row and the last). Per attention layer,
  of which there are twelve: its keys 2,048 bytes and its values 2,048 (the "49 KB" of the estimate),
  the indexer's raw key 512 and a quarter of a pooled key, 128; once, the rotation table's
  256; and a row of the new scores' buffer, a byte a position for each position of a batch
  (1,024). The engine before this commit loads 2,682 and 2,318 experts at 32,768 and 49,152:
  the scores' buffer takes the room of 12 and 18.
- **What it costs a token is the experts that leave VRAM for the CPU**: its experts that are
  there go from 9.2 to 16.6 ms of a token, and the picks stood in for from 5.2 to 7.5%. The
  layers up to their picks are 10.24 to 10.28 ms at every size (10.21 and 10.18 before the
  commit at the first two sizes: before a context holds 2,051 positions the scores' kernel
  has nothing to compute, and its dispatch and idle workgroups cost 0.03 to 0.07 ms).

**What a filled context adds to a token** (kbench, the step as qwen4.rs submits it, random keys
and values up to the position: only the timing is real; `h6-fill.txt`):

| positions held | 2,000 | 10,065 | 17,000 | 32,000 | 49,000 | 65,000 | 98,000 | 131,000 |
|---|---|---|---|---|---|---|---|---|
| the layers up to their picks, ms | 10.34 | 10.62 | 10.75 | 10.87 | 11.13 | 11.35 | 11.79 | 12.30 |

0.015 ms for every 1,000 positions held, 2.0 ms at 131,000: the indexer scores every block
there is, and one workgroup a position chooses among them. So a token at a full context, by
sum (the table above plus this growth; not run): 26.0, 26.7, 28.6, 31.9 and 34.8 ms at the
five sizes, 38, 37, 35, 31 and 29 tok/s, as long as the experts in memory are the reply's.

**A real prompt fills 16,458 positions inside a job** (the encyclopedia's text six times over,
`wiki-x6-tokens.bin`: 122 to 132 s of reading in batches of 1,024), and what follows it is
another matter than the context's size. The first 60 tokens after it are written at 20.2 tok/s
with `--ctx 32768` and at 17.1 with `131072` (`h9-long.txt`), where the same build writes 39.2
and 30.5 after the prompt of 1,354. VRAM then holds 24.7% and 15.8% of the written picks (68.2%
and 34.3% after the short prompt), 14.0% and 18.8% of the picks are stood in for, and a token
waits 11.5 and 15.5 ms for reads: a long read leaves the prompt's experts in VRAM and RAM,
not the reply's (`results/qwen.md`, "a reply starts with the wrong experts in VRAM"). The
layers up to their picks are 10.84 and 10.86 ms there, where kbench has 10.75 at 17,000.
Against the engine before the commit on that prompt, the hot set pinned at 6.5 GB
(`h7-long.txt`): the layers up to their picks 11.83 to 11.03 ms.

**If old positions are to cost less VRAM** (what each would take and buy; the first two were
then built: "Old positions for less VRAM" below):

| what | what it takes | what it buys |
|---|---|---|
| the indexer's raw keys in a ring: a block's four are read once, when the block is pooled, and never again | two kernels index by position modulo the ring (a batch and three positions); a checkpoint carries the raw keys of its unfinished block (at most 3 x 512 bytes x 12 layers); the same bits | 6.1 of the 58.1 KB a position: 73 experts at 32,768, 145 at 65,536, 291 at 131,072 (605 to 896) |
| keys and values as 16-bit floats | the kernel that files them packs, the attention's two unpack; **not the same bits** (a key's 24 bits of mantissa become 11), so it needs a decision and the yardstick of `results/qwen-lossy.md` | 24.6 KB a position: 291 experts at 32,768, 583 at 65,536, 1,165 at 131,072; and the attention reads half the bytes |
| the scores' buffer for 64 positions of a batch at a time | the batch's indexer in sixteen dispatches with an offset each; the same bits | 0.9 KB a position at batches of 1,024: 45 experts at 131,072 |
| old blocks' keys and values in RAM, the chosen ones brought up | the choice is made on the GPU inside the layer, so each attention layer would wait for the CPU and for up to 8 MB over PCIe | not cheap: some 100 MB a token to carry |

## What a token spends in no layer

`KEYHOLE_TIMES` now says it (main 6c7cf44). The code reply, 100 tokens never waiting, the hot
set pinned at 6.5 GB (`h20-around.txt`; and `h22-rows.txt` with the rows read while the first
layer runs, below), ms a token on the CPU's clock, one run each:

| | main 6c7cf44 | the rows under the first layer |
|---|---|---|
| the caller, between two tokens (choosing the token, printing) | 0.03 | 0.03 |
| the token's rows from the SSD | 1.64 | 0.36 |
| the read-ahead | 0.14 | 0.14 |
| from there to the first layer's submission | 0.14 | 0.12 |
| the layers | 21.71 | 21.78 |
| the moves | 0.93 | 0.99 |
| until the logits are in RAM, and copying them out | 0.38 and 0.08 | 0.33 and 0.07 |
| a token | 25.05 | 23.83 |
| tok/s | 39.3 | 41.3 |

**3.3 ms of a token were in no layer** (2.1 now), and none of it is a kernel:

- **The rows, 1.64 ms: 0.36 now, and 41.3 tok/s for 39.3** (a commit of its own). A token's
  sixteen n-gram rows (90 bytes each, of a table of 320 million rows, 28.8 GB) were read from
  the SSD and waited for before anything went to the GPU. The n-gram layer is the model's
  second, so the sixteen reads now start when the token comes in (on reader threads of their
  own: the experts' pool, which carried them, is what the first layer needs), the first
  layer is submitted at once, and the rows are taken where the first layer's CPU part ends,
  before the event behind which the GPU copies them for the second layer: the same bytes in
  the same place, so the same bits (`--still` f6619eb5c28cdb77; `back` with the head
  44fb1d4e934ae8fc). The 0.36 ms left is the wait where the second layer needs the rows: the
  sixteen reads take about 1 ms beside the experts' reads on the drive (70 us each on a quiet
  drive, by the comment in `rows`), and the first layer gives them 0.7. **Tried and not
  kept:** asking for the experts that the moves took out of VRAM only where the rows are
  taken, so that the two do not share the drive. The rows were then waited for 0.70 ms and
  the layers' own reads 1.51 ms for 1.09: 39.9 tok/s. Keeping recent rows in RAM would skip
  the drive only for a token whose pair's and triple's rows are both held: 12 to 29% of the
  tokens written in the kept runs (`ngram_hits.py`); not wanted for now.
- **The caller, 0.03 ms**, since the choice of the most likely token is one reduction for every
  caller (main 6c7cf44): `kbench argmax` has 246 us for the fold as it was and 24 now, and a
  draw at temperature 1 takes 43 us in all. A server made the fold twice a token.
- **The moves, 0.93 ms on the CPU's clock, are off a token's path already, but for 0.1 ms.**
  They are made while the GPU computes the output, and that takes 1.24 ms on the GPU's clock.
  On the CPU's clock the logits are in RAM 0.93 + 0.38 = 1.31 ms after the last layer's part
  (0.99 + 0.33 = 1.32 on the second run): without the moves they would be there some 0.08 ms
  sooner, no more. The copies that the moves leave the GPU (an expert is 2.9 MB, so 0.1 ms
  each at the rate below, 8 a token at most) run behind the output, under the CPU's first
  steps of the next token: the GPU's clock leaves 0.63 ms a token between one token's output
  and the next token's first layer, and the CPU's steps there take about 0.5 (2.27 and 2.10
  before the rows' change: the same 0.15 between the two clocks, so the copies do not show).
  **So getting the moves off the path takes nothing today.** Two changes would put them on
  it, each with its cure: an output faster than the packing (then the packing goes to the
  pool's threads, idle at that moment); and less than 0.8 ms on the CPU between two tokens
  (then the copy of a mover of layer l goes into the commands of the layers before l of the
  next token, where the GPU idles for the CPU's experts anyway: a mover must be in VRAM
  before its layer's picks of the next token, or exact mode's hash with moves changes). What
  the moves do cost is the drive's: the experts that leave VRAM are read back into RAM, up
  to 23 MB a token beside the token's own reads (the rows' trial above).
- **RAM that the GPU can read by itself: the one form of the GPU and the CPU working at once
  that is not built.** (Built: a layer's VRAM experts while the CPU computes RAM's; a layer's
  commands submitted before the CPU's part of the layer before; the moves and the n-gram rows
  under the GPU's work.) `kbench pcie` (`h18-pcie.txt`): the GPU copies RAM into VRAM at 28.8
  GB/s by itself, 27.5 in pieces of one matrix, and loses nothing of it beside 8 or 12
  threads reading RAM; those read 53.4 to 54.5 GB/s meanwhile, where they read 62.0 to 62.2
  alone. **RAM gives the two together 82 GB/s where the CPU alone gets 62**: the GPU's copies
  do not pass the core die's link. So the GPU, which idles 8 to 9 ms a token for the CPU's
  sums, could fetch some of a layer's experts from RAM and compute them itself.
  - **What it would take in store.rs:** RAM's experts in memory the GPU copies from
    (`Gpu::host`, as the moved experts' places and a checkpoint are) in place of the store's
    one locked allocation: 24 GB, which no run has asked of the driver. And laid out as VRAM
    holds them (`kernels::split`, which a move does an expert at a time today), so that the
    CPU's kernel reads that layout too, or a kernel on the GPU turns the file's.
  - **In a layer's pass:** which experts to fetch is known only with the layer's picks; a
    copy's place in RAM is fixed when its command is recorded, and a layer's commands are
    recorded and submitted before its picks exist. So a second submission a layer, after the
    picks: the copies, the experts' kernel on the places they land in, a table of which
    picks are the GPU's; and a rule that both sides follow without a word for which of the
    layer's experts in RAM those are. The GPU already adds the CPU's sums to its own.
  - **What it could give at most:** of the 8.6 ms a token that the CPU's experts take on the
    code reply, 7.3 are RAM's rate (163 experts at 45 us; the rest is 27 us a call). At 82
    GB/s for 62 that is 1.8 ms of a 24 ms token, with a perfect split and nothing paid for
    it; in a session, where the CPU has 10.8 ms of experts, 2.6 of 33. In whole experts it
    is less: a layer has 3 to 5 of them in RAM, the GPU needs 99 us to fetch one and 6 to
    compute it, and the CPU 53 us for each of its own beside that. One of a layer's experts
    given to the GPU saves 26 us a layer on the code reply: 1.2 ms a token, before what the
    second submission costs.
  - **What speaks against it:** the prize is 4 to 7% for a second submission in every layer,
    a second layout and 24 GB of RAM in the driver's hands. An expert in VRAM costs 5.6 us
    where a fetched one costs 105, and the same effort buys more experts in VRAM (the ring's
    288 at 131,072, the switch's 1,175). Exact mode's hashes would follow the split's rule as
    they follow the hot set, because the GPU's kernel and the CPU's differ in their last
    bits. And only copies in a row were measured here, none asked for in the middle of a
    layer. Not built, and not what I would build next.
- **The hand-off, 29 us a layer.** On that run the CPU spends 11.42 ms a token encoding and
  waiting for the picks where the GPU works 10.01 ms up to them: the 1.41 ms between are the
  hand-off both ways. The mechanism's own round trip is 9.5 to 9.8 us seen from the CPU
  (`kbench gaps`), a layer's commands are submitted before the CPU's part of the layer before
  begins, so nothing waits for encoding, and watching the word in RAM instead of the event
  gains 0.3 us. Nothing found to take.

## A prompt's tail and a long read: where the hot set goes

Not kernels either: what a real session's logs and my runs show; one cure built and
measured (a short piece trades nothing), and **one cause I gave in the first version of this
section taken back** (below, "A long read").

**A prompt's tail of 19 to 59 tokens takes 0.7 to 1.5 s** (a real session: 19 tokens in
0.93 to 1.29 s, every request). A tail is a batch's piece. What its layers spend, from the
scripted sessions' server logs (`pieces.py` over `e2-session-*.server.log`; medians, ms a
layer):

| the tail's tokens | pieces | until the picks are read | the moves and the shared expert | the CPU's experts | the 48 layers, s: least, median, most |
|---|---|---|---|---|---|
| 19 | 8 | 2.5 | 4.0 | 8.4 | 0.64, 0.71, 0.91 |
| 27 | 3 | 2.7 | 3.4 | 8.3 | 0.65, 0.67, 0.72 |
| 32 | 19 | 3.5 | 4.2 | 16.5 | 0.87, 1.09, 1.70 |
| 40 | 14 | 3.8 | 4.7 | 19.3 | 0.98, 1.35, 1.60 |
| 59 | 11 | 4.8 | 0.6 | 25.8 | 1.37, 1.50, 1.56 |

A piece is routed exactly (what the drive holds is read and waited for, where a written token
stands in for it), and it trades experts into VRAM by its own picks. The first 400 tokens of
the code prompt read in pieces of N, from the warm-up's hot set (`h15-tails.txt`, one run
each):

| pieces of | tok/s | experts moved into VRAM | the picks VRAM held |
|---|---|---|---|
| 8 (they go as a step does) | 33.5 | 100 | 12.2% |
| 19 | 25.2 | 8,887 | 71.8% |
| 40 | 30.6 | 7,807 | 77.1% |

A piece of 19 moved 423 experts, 1.2 GB, on the evidence of 19 tokens, and steps of 8 read the
same text faster with an eighth of its picks in VRAM.

**A cure tried: a piece of fewer than 256 positions trades nothing** (`--trades N`, 0 for
the way before; one condition in `piece`, a commit of its own). Its picks still count for
the steps' moves that follow (`recent`). Pieces of 256 positions or more trade as before
(what written tokens used first, then the piece's own counts): the cure does not reach them.
- **Exact mode's bits** (`h23-trades.txt`): `--still` f6619eb5c28cdb77; with moves a token at a
  time 17824bbef4fa73ec and 88 moved, as before (steps trade as they did). The gate as one
  batch of 46 without `--still` then gives the `--still` hash, f6619eb5c28cdb77, because its
  piece moves nothing; with `--trades 0` it gives af0aea7703ac6ea4 and 939 moved, as before.
  Both were predicted before they were run.
- **What it gives a tail** (the scripted session's short form, the way before and the cure on
  one build, one run each; `h23-short-before.txt`, `h23-short-after.txt`): the two tails of 32
  tokens are read in 1.24 and 1.03 s for 2.05 and 1.34. Their layers' "moves and the shared
  expert" are 0.1 ms a layer for 10.0 and 1.9; the picks need not be run a second time for
  newcomers (2.7 and 2.6 ms a layer for 4.3 and 3.7). A read's last piece of 59: 0.1 for 1.1.
- **What it does not show: a faster reply.** The two runs wrote the same first two replies
  (98 and 81 tokens; VRAM 49.5% of their picks both times, then 60.6% for 61.2%) and parted
  at the third (255 tokens ended by a call for 384 cut at the limit), so the replies after
  the tails are other replies: 146 tokens at 29.4 tok/s with 49.3% of their picks in VRAM,
  where the way before had 77 tokens at 26.8 tok/s and 54.0%.
- **What a tail's trades do, and why the cure may cost the reply after it.** A piece ranks a
  layer's experts by `standing`: the conversation's written uses first, the piece's own picks
  second. While a reply is written its steps move into VRAM what was used lately (8 a token);
  the tail before the next reply then puts back each layer's most written experts of the
  whole conversation (the tail after a reply of 384 tokens moved for 10.0 ms a layer, the one
  after 77 tokens for 1.9). With the cure the next reply starts from what the last reply's
  steps left. Which of the two serves it better these two runs cannot say: the one pair of
  replies that is the same text either way differs by 0.6 points in favour of the trades
  (after a last piece of 59, which moved little), and the pair after the tail that moved
  much is of two texts.
- **The proof: the same session in exact mode**, where a reply's text does not depend on
  what memory holds (`lab/session.sh qwen-exact short` with `--moves 8`, the steps' moves of
  a never-waiting session; `h23-exact-before.txt`, `h23-exact-after.txt`, one run each). The
  five replies are the same either way (102, 87, 232, 149 and 384 tokens). **The reply after
  the tail has 46.4% of its picks in VRAM with the cure for 46.9% (149 tokens, 15.0 tok/s
  for 14.8)**; the one after a last piece of 59 has 56.7% for 56.8%; the two whose reads
  trade either way have 45.6% for 45.7% and 43.1% for 43.1%, which is what two runs differ
  by. The tails are read in 1.23 and 1.05 s for 1.56 and 1.43 (their moves 0.1 ms a layer
  for 6.8 and 4.1). Not shown by it: the last reply's share, which the server prints only at
  the next prompt; it wrote its 384 tokens in 28.93 s for 28.15, where the four before it
  are 0.3 to 1.9% faster with the cure, and the same work differs by 1.3% between the runs.

So a tail's trades cost 0.3 to 0.8 s and give the reply after them half a point of its
picks in VRAM, some 0.04 s on 149 tokens: the cure is made the default (`--trades 0` is the
way before).

| request | read, tokens | read s: before, cure | written, tok/s: before | written, tok/s: cure | VRAM's share of the reply's picks: before, cure |
|---|---|---|---|---|---|
| 1 | 1,365 | 15.45, 14.94 | 98 at 29.9 | 98 at 31.3 | 49.5%, 49.5% |
| 2 | 2,107 | 16.59, 16.02 | 81 at 30.6 | 81 at 32.1 | 61.2%, 60.6% |
| 3 | 634 | 6.03, 5.63 | 384 at 26.0 | 255 at 30.2 | 46.7%, 46.5% |
| 4 | 32 | 2.05, 1.24 | 77 at 26.8 | 146 at 29.4 | 54.0%, 49.3% |
| 5 | 32 | 1.34, 1.03 | 82 at 32.5 | 298 at 28.7 | not printed (the session's last) |

Requests 1 to 3 do the same work either way (their pieces are of 256 positions or more, but
for the 59), so their read seconds show what two runs differ by: 0.4 to 0.6 s on 6 to 16 s.

**A long read: the cause I gave was wrong.** 60 tokens after a prompt of 16,458 are written at
20.2 tok/s where the same build writes 39.2 after a prompt of 1,354: VRAM holds 24.7% of their
picks for 68.2%. I wrote that this was the read's last piece of 74 tokens re-ranking VRAM by
its own counts. With that piece trading nothing the same run gives 18.7 tok/s and 23.0%
(`h23-trades.txt`): **the short last piece is not the cause.** What stands is the module
documentation's own sentence: what VRAM holds when a reply starts is what the prompt before
it left, each layer's most picked experts of the last piece that traded.
- **What this prompt can show:** that 16,458 positions read in batches load and run, what the
  layers up to their picks cost there (10.5 ms a token), and that 60 tokens which RAM and
  VRAM were not ready for are written at half the speed: a quarter of their picks in VRAM,
  16.5% in neither, 18 ms a token waiting for reads.
- **What it cannot show:** what a real long read costs the reply after it. The prompt is one
  encyclopedia text six times over. I take it, without having looked at the 60 tokens, that
  the model goes on with the text's beginning a seventh time: a passage that the last piece
  read (the text's end) says little about. After a real file or a tool's result the reply is
  the model's own text, and a piece leaves in VRAM what the conversation's written tokens
  used before it ranks its own picks (`standing`). The real sessions are the evidence for
  that case (the next section), not this run.

## A session's speed against the short reply's 39 tok/s

The short reply (code after a prompt of 1,354 tokens, one reply from a fresh load) writes 39.2
tok/s with 68.2% of its picks in VRAM. The real sessions with Claude Code write 32 to 33
(`results/cache/client/session-4.log`, context 32,768; `session-5.log`, context
65,536 and effort high; counts and seconds only: the server's line of each request and the
line of where its reply's tokens found their experts, no rig job):

| | session 4 | session 5 |
|---|---|---|
| requests, tokens written, tok/s | 32, 53,091, 32.9 | 36, 61,031, 32.1 |
| prompt tokens read, seconds | 5,410 in 100 s | 15,890 in 205 s |
| replies with under 50% of their picks in VRAM | 9 replies, 2,340 tokens, 27.4 tok/s | 20, 6,535, 27.9 |
| with 50 to 60% | 14, 29,897, 31.9 | 14, 33,928, 33.1 |
| with 60% or more | 9, 20,854, 35.2 | 2, 20,568, 31.9 |
| replies of fewer than 600 tokens: tok/s, VRAM's share at the median | 27.7, 46.7% | 29.0, 49.0% |
| of 2,000 tokens or more | 33.2, 60.3% | 32.9, 57.5% |
| after a read of fewer than 64 tokens | 25 replies, 33.5 tok/s, 57.8% | 7, 33.8, 54.1% |
| after a read of 256 tokens or more (the context kept) | 1 reply of 185 tokens, 26.5, 37.2% | 15, 28.9, 49.3% |
| the first reply after starting from zero | 30.4 (8,192 tokens, 59.8%), 29.6 (249, 47.3%), 31.0 (3,857, 54.9%) | 26.0 (72 tokens, 35.8%), 28.6 (4,184, 61.8%) |
| reads of fewer than 64 tokens | 25, 1.57 s each at the median, 41 s in all | 7, 2.49 s each |

- **A reply's rate follows VRAM's share of its picks**: 27 to 28 tok/s under 50%, 32 to 33 at
  50 to 60%, 35 at 60% and more in session 4. By session 4's three rows a point of the share
  is some 0.5 ms a token (36.5, 31.3 and 28.4 ms at 46.6, 57.0 and 62.7%), and the short
  reply's 68.2% and 25.5 ms lie on that line. **Over all its written tokens session 4 has
  58.9% of the picks in VRAM and session 5 has 56.3%, where the short reply has 68%: that is
  their 32 to 33 tok/s for 39.**
- **A reply starts low and recovers**: the short replies are the slow ones (under 600 tokens:
  27.7 and 29.0 tok/s at 47 and 49%), the long ones reach 33 at 58 to 60%. So what a reply
  finds in VRAM when it starts is worth less than what its own steps then move in, 8 a token.
- **The reply after a long read** (session 5, where a tool's results of 300 to 2,266 tokens
  come back often): 28.9 tok/s at 49.3% for 33.8 at 54.1% after a tail. These are also the
  short replies (13 of the 15 under 800 tokens), so the two causes are not apart in the logs.
- **The first reply after a start from zero**: the two long ones are slower than their share
  says, 30.4 tok/s at 59.8% (session 4's first, 8,192 tokens) and 28.6 at 61.8% (session 5's
  after its restart, 4,184 tokens), where session 4's later replies at 59 to 61% write 34.7
  to 36.9. The three other starts from zero (72 to 3,857 tokens) are on the line or above
  it. That is 3 to 6 ms a token which the logs do not take apart: they have no clocks. It is
  not standing in (3.9 and 3.0% of the two replies' picks are stood in for, 4.4 to 6.6% of
  the later ones') and not the drive's share of the picks (0.1% as later). One real
  session with `KEYHOLE_TIMES=1` in the server's environment would say where the time
  goes.
- **Reading** is 6% of session 4's time and 10% of session 5's; the tails alone 41 s of
  session 4's 1,716.

What would move a session toward the short reply's rate, by these numbers: more experts in
VRAM (100 are 0.35 ms a token: the ring and the 16-bit keys and values below); a reply's
first hundreds of tokens, for which nothing here is built; and, far behind both, the tail's
own time (the cure tried above: 0.3 to 0.8 s a request).

## What is left above the floor on the GPU's side, and the verdict

**The profile with the four rewrites** (`kbench step 10065 1 10`, one timestamp after every
kernel, `h17-step.txt`). The layers up to their picks take 10.36 to 10.39 ms as qwen4.rs
submits them, 11.78 to 11.80 with the four rewrites off (`h16-rows.txt`); the floor of their
bytes at 540 GB/s is 7.29 ms. **3.1 ms are above the floor, where the first pass left 4.6.**
By kind, timestamped (each kernel pays 1 to 1.6 us for its own timestamp, 0.7 ms in all, so
these sum to 4.2):

| above the floor, ms a token | |
|---|---|
| the four narrow products (hc down and up): 0.15 to 0.26 each | 0.84 |
| the attention: its scores 0.31, attend 0.21 | 0.53 |
| the router's picks (one workgroup a position) | 0.47 |
| lowrank and combine (192 dispatches) | 0.39 |
| linear out | 0.34 |
| the two write-backs | 0.34 |
| the attention's and the indexer's products, preps and pool | 0.29 |
| linear in | 0.26 |
| the indexer's scores and select (at 98,000 positions: 0.31 and 0.78) | 0.20 |
| the delta rule and the convolution | 0.20 |
| the router's product | 0.18 |
| the hand-off's copies, the first kernel, the n-gram's | 0.13 |

At a long context the choice is what grows: at 98,000 positions the indexer's scores take 0.59
ms (their floor 0.28) and the choice 0.78, its 256 threads waiting for each of 96 loads a pass.
Asking ahead as the products do would take perhaps half of that; it pays only if contexts of
100,000 positions come into use.

**The verdict on the GPU's side.**
- **What I checked myself:** the first pass's profile (it holds, kernel by kernel), its floor
  (534 GB/s for its 547: it holds), and its "nearly mined out" (it did not hold: four more
  rewrites that keep the bits took 1.4 ms of 11.8 off the layers up to their picks, and every
  one of those ms is off a written token).
- **What is left above the floor after me:** 3.1 ms of 10.4 at 10,065 positions. No kernel kind
  holds more than 0.5 of it: the picks' serial part 0.47, the four narrow products 0.84
  together, the attention 0.53, the dispatches themselves some 0.7. A third pass of this kind
  would find 0.3 to 0.6 ms: the picks, the narrow IQ4_NL pair, and at 100,000 positions the
  choice.
- **Whether a third look is worth anyone's time: not on the kernels.** Half a millisecond is 2%
  of a token, and this pass's own numbers point elsewhere, each larger: the token's rows (1.64
  ms, above); VRAM as the currency (100 experts are 0.35 ms a token: the raw keys' ring and
  16-bit keys and values, below); the moves and what the GPU can read of RAM by itself (0.93
  ms, and 20 GB/s that the CPU's experts do not have); what VRAM holds when a reply starts
  (a session's 32 to 33 tok/s for the short reply's 39); a prompt's tail (0.7 to 1.5 s a
  request).

## Old positions for less VRAM

The first two rows of the table above ("If old positions are to cost less
VRAM").

- **The indexer's raw keys in a ring** (the same bits; a commit of its own). IDX_PREP and
  IDX_POOL place a position at its place modulo a ring of a run's positions and four more, a
  multiple of four so that a block's four keys lie side by side; a checkpoint carries each
  layer's four raw keys of the block it falls in (2 KB a layer of its 118 MB); the head's
  layer keeps every position's. A test pools forty positions through a ring of twelve and
  through one that holds them all and wants every pooled key the same. It gives back 6.1 of
  the 58.1 KB a position. **Measured at a context of 131,072** (the launcher's flags, the
  code prompt and 60 tokens, one run, `h24-ring.txt`): **893 experts in VRAM for 605**; the
  60 tokens find 42.7% of their picks in VRAM for 34.3% and are written at 34.1 tok/s for
  30.5 (the 30.5 is the size table's build, which also lacks the pieces merged since: the
  rows alone are 1.2 ms a token); the layers up to their picks take 10.07 ms. At the smaller
  contexts it is 77 experts at 32,768 and 127 at 65,536 (the table at this section's end;
  73 and 145 by the bytes). The bits: `verify --still`
  f6619eb5c28cdb77 and the budget-of-8 file 0887f49479e0968f (a step's ring is twelve
  positions there, so it goes round); `back` 2ccb92608d152a86; `back --top-k 8 --batch 3`
  9c2f4a523203dc10 (back to position 36), and with `--at 43` the same bits at 9 of 9 rows
  after going back to 42, a checkpoint inside a block of four, whose raw keys it carries.
- **Keys and values as 16-bit floats, behind `KEYHOLE_KV16`, off by default** (not the same
  bits: 24 bits of mantissa become 11; a commit of its own). Variants of the three kernels
  that file and read them (`k::kv16`: the kernels' text with its loads and stores swapped;
  the kernels themselves untouched, so without the switch the sources are the gated ones)
  and buffers half as long: 24.6 KB a position. With the switch off: `verify --still`
  f6619eb5c28cdb77, the budget-of-8 file 0887f49479e0968f. No default changes: turning it on
  is a decision. What it costs and what it buys (`h25-kv16.txt`, `h25-session-kv16.txt`,
  `h26-head-kv16.txt`; one run each):
  - **The output, the switch alone** (exact routing, the hot set pinned, the two kept exact
    replies followed for 250 tokens each): the same most likely token at 245 of 249 positions
    on the code reply and 242 of 249 on the prose, KL 5.21e-3 and 3.70e-3 on average. For
    scale: never waiting itself has 240 to 244 and 233 of 249 on the same two replies, KL
    1.5e-2 and 2.7e-2 (qwen4.rs's record).
  - **The scripted session** of eight requests, never waiting, once with the switch: no
    reply ran to its limit without a call (0, 0, 1, 1 and 1 in five sessions without it);
    1,525 tokens at 31.0 tok/s.
  - **Speed, the launcher's flags, the code prompt:**

    | context | experts in VRAM: with the switch, without | written, tok/s | VRAM's share of the written picks |
    |---|---|---|---|
    | 32,768 (200 tokens) | 3,039, 2,748 | 43.1, 42.8 | 71.7%, 70.2% |
    | 131,072 (60 tokens) | 2,068, 893 | 41.3, 34.1 | 62.3%, 42.7% |

    At the default context it buys nothing that one run shows: the 291 experts it adds are
    the least used of the hot set. At 131,072 it buys a fifth. The layers up to their picks
    take 9.88 and 9.98 ms with it for 9.95 and 10.07.
  - **The drafting head with it** (never waiting, 32,768, the same 200 tokens): 40.7 tok/s
    at 3.51 tokens a pass (57 passes; 166 drafts, 143 kept), with 2,179 experts in VRAM and
    63.9% of the picks there; without the head 43.1 tok/s with the switch and 42.8 without
    it. **The head still loses**: its room is 860 experts, which the switch's 291 do not
    give back, and they cost it 6 to 8 points of the picks.

**What a context size costs on the build as it now stands** (the rows read under the first
layer, the raw keys in a ring; no switch; the launcher's flags, the code prompt of 1,354
tokens and 60 written, one run each; the first table's build in brackets):

| `--ctx` | experts in VRAM | written, tok/s | VRAM's share of the written picks | picks stood in for |
|---|---|---|---|---|
| 32,768 | 2,748 (2,671) | 43.2 (39.2) | 68.8% (68.2%) | 5.1% (5.2%) |
| 49,152 | 2,426 (2,300) | 42.4 (38.6) | 66.2% (64.5%) | 5.4% (5.6%) |
| 65,536 | 2,129 (2,002) | 40.9 (36.2) | 63.0% (61.7%) | 5.8% (5.9%) |
| 98,304 | 1,510 (1,289) | 38.6 (32.9) | 54.9% (51.2%) | 6.4% (6.6%) |
| 131,072 | 893 (605) | 34.1 (30.5) | 42.7% (34.3%) | 7.2% (7.5%) |

## What the documentation says of what this work leans on

- **WGSL promises no bits.** Its specification lets an implementation reassociate, and fuse
  where the result is at least as accurate ("An implementation may reassociate operations."
  "An implementation may fuse operations if the transformed expression is at least as accurate
  as the original formulation."), and gives `fma(x, y, z)` only the accuracy of `x * y + z`:
  it may be an ordinary multiply and an ordinary add (W3C, WGSL, "Reassociation and Fusion",
  "Accuracy of Concrete Floating Point Expressions", `fma`). So "the same bits" is a property
  of this driver's compiler on this card, held by the gates' hashes and by nothing else. What
  I saw of it: asking the memory for words earlier never moved a bit; a sum whose operands
  come from workgroup memory instead of a buffer, or whose product is computed by another
  thread than the one that adds it, did (two trials of the attention's scores: its output
  moved by up to 9.5e-9 and 2.6e-8), and so did a multiply-add written in another order of
  statements (the delta rule).
- **The CPU kernel's two instructions.** `VPERMPS` on 512 bits takes each index's low four
  bits (its operation in Intel's manual: `SRC1[i+3:i]`), so a byte of two codes indexes the
  sixteen levels with no mask for the low code; `VCVTPH2PS` converts every half exactly
  ("If case of a denormal operand, the correct normal result is returned. MXCSR.DAZ is
  ignored"; its only exception is Invalid). `kbench bits` holds both against the kernel as
  it was, special scales among them.
- **The RAM's 63 GB/s** is not the core die's link at its clock: with the fabric clock 6.5%
  higher, the rate stayed (above). What holds it is not known yet.
- **The card:** 80 compute units of 64 lanes (AMD's figures: 5,120 stream processors). The
  rated 576 GB/s of its memory (256 bits at 18 Gbit/s) is the first pass's figure; AMD's own
  page did not load for me, so I could not confirm it.

## Repeating the second pass's two rows (one short rig job each)

```
# 1. The CPU's experts against the RAM's rate (some 100 s): the RAM, then the code reply with the hot set pinned.
bash $MAIN/rig.sh NAME 170 bash -c "engine/target/release/kbench.exe ram 4 | head -12; KEYHOLE_TIMES=1 engine/target/release/keyhole-engine.exe run $MFLASH $WARMQ $C/qwen-engine/code.bin --tokens 200 --ctx 32768 --ram-gb 24 --no-wait 0 --vram-gb 6.5 | grep 'clock, ms a token'"
#    expect: 62 to 63 GB/s from 2 threads on; on the CPU's clock "the experts that are there" 8.2 to 8.4 ms a
#    token, "23 to 24 us a call and 44.6 to 45.0 us an expert" (an expert's floor at 62.8 GB/s: 44.0 us)

# 2. The second pass's four GPU rewrites off and on, on the step as qwen4.rs submits it (some 40 s):
bash $MAIN/rig.sh NAME 120 bash -c 'for s in "KBENCH_AHEAD=1 KBENCH_WRITE=old KBENCH_SELECT=one KBENCH_ATTEND=one" "X=0"; do env $s engine/target/release/kbench.exe engine 10065 1 10; done'
#    expect, up to the picks: 11.8 / 10.4 ms, and d29286fdfb97a292 for the first step's logits both times

# Every rewrite's bits against the kernel it replaced (some 30 s):
bash $MAIN/rig.sh NAME 120 engine/target/release/kbench.exe rewrites
#    expect as its last line: the same bits
```

## Not done, not checked (the second pass)

- **Large pages**: not tried, as asked; by the RAM's numbers they would matter by less than 2%.
- **A context past 16,458 positions filled by a real prompt**: minutes of reading, past a job's
  limit. Beyond that size: loads, short runs, and kbench's step on random keys up to 131,000.
- **The head's yardstick** (the scripted session sampled, with and without `--head`) and the
  head's pass taken apart by the new timing lines: dropped for the rig's time. The head was
  measured once more, on the code reply with the 16-bit switch (above): it still loses.
- **The 16-bit switch** is measured on 500 tokens under exact routing, one session and three
  loads. Not with it on: the context going back, the head's gate, the contexts between
  32,768 and 131,072, the lossy yardstick's tasks.
- **The rows' last 0.36 ms** (the sixteen reads take about 1 ms beside the experts' reads):
  no cure found but the cache of recent rows, which was not wanted.
- **The ring's own share of the tok/s** at each context is not apart from the rows' in the
  size table; its experts are (77 more at 32,768, 126 at 49,152, 127 at 65,536, 221 at
  98,304, 288 at 131,072).
- **A prompt's tail as short runs** (a step's way, 8 positions at a time): seen to read faster
  on one run from a cold hot set (`h15-tails.txt`), not built. The piece that trades nothing
  below 256 positions is built and measured (above), on one reply after one tail with the
  same text either way; the session's last reply, 2.8% slower with the cure on one run, has
  no line of its picks.
- **What a real long read costs the reply after it**: my synthetic prompt cannot show it, and
  the logs of real sessions do not part it from the reply's length. The 60 tokens written after the
  synthetic prompt were not looked at.
- **The two long first replies** (3 to 6 ms a token slower than their share of picks in VRAM
  says) were not taken apart: the logs have no clocks.
- **The task yardstick under the wait rules**: not run to its end (the rule was withdrawn).
- **AMD's page** for the card's memory rate did not load; the 576 GB/s is the first pass's.
- No control was run. A subset of every piece's gates was run twice.

# The third pass: VRAM for experts, and the code reply at 50 tok/s behind two switches

A study of 2026-11-26. The aim: 50 tok/s on the short code reply, never waiting. The records named three things to take:
the two projections of `results/qwen-lossy.md` in 4 bits, `KEYHOLE_KV16`, and the output
matrix in two steps. Outputs are in `results/cache/qwen-lean/` (not shipped) (a* the
switch, b* the allocator, c* the output matrix, d* what VRAM holds, e* the session, f* the
tasks, g* the batch's size and the last run; `run.sh` holds every engine run's command,
`vram.py` the list of buffers). Every number is one run.

**In short:**
- **The same bits, 44.0 tok/s for 41.9.** wgpu's allocator gave every buffer under 32 MiB a
  block of the next power of two. This model's buffers of 1 to 32 MiB now get memory of
  exactly their size while it loads: 3,013 experts in VRAM for 2,891, for every mode, exact
  included. It is the default (main 1e8a03a and 39f168b).
- **`KEYHOLE_IQ4`, off by default** (main 61f1267): `attn_qkv_gate` and `attn_q` from the lossy
  study's IQ4_NL copies. 944 MB less: the layers up to their picks take 8.51 ms for 9.97, and
  VRAM holds 3,355 experts. Against exact it costs a KL of 2.7e-2 on the code reply and 9.0e-3
  on the prose reply: on code, more than never waiting itself costs.
- **With `KEYHOLE_IQ4` and `KEYHOLE_KV16` the code reply is written at 50.0 and 51.0 tok/s**
  (two runs of the same text; 3,646 experts in VRAM, 78.2% of the picks from VRAM). Without a
  switch it is 44.0: 50 is not reached with the same bits.
- **The lossy study's 1.9 ms shows as 1.45**: its IQ4_NL product was assumed to read as many
  bytes a second as the Q8_0 one, and it reads fewer.
- **The output matrix in two steps was measured and not built.** For what the sampler can
  draw to be exact, no count of candidates is safe by argument, a rule that is safe given a
  bound on the error takes 80 to 430 rows a token, and the bound itself can only be measured.
  It would be worth about 0.75 ms and would move every gate.
- **A smaller batch does not pay.** A batch's rows are 620 MB; batches of 512 or 256 give VRAM
  116 or 173 more experts and read the code prompt at 78 or 64 tok/s for 112.
- **With both switches**, once each: the scripted session wrote 1,054 tokens at 36.1 tok/s
  with one reply at its limit without a call (0, 0, 1, 1, 1 without the switches), and the
  five developer tasks were solved, 5 of 5.

## The runs

`MAIN`, `C`, `MFLASH`, `WARMQ`, `E` as in `results/README.md`. The speed of a line below is always

```
KEYHOLE_TIMES=1 [KEYHOLE_IQ4=$C/qwen-lossy/iq4] [KEYHOLE_KV16=1] $E run $MFLASH $WARMQ $C/qwen-engine/code.bin --tokens 200 --ctx 32768 --batch 1024 --ram-gb 24 --no-wait 0
```

the launcher's flags, the code prompt of 1,354 tokens, then 200 written tokens (the second
pass's tables wrote 60 or 200). The driver's budget read 15.86 GB this evening where the
second pass had 15.46, so the build as it was holds 2,891 experts here where that pass had
2,748. **Never waiting, a run with another hot set writes another text**, and the text moves
a run's tok/s by 1 to 1.5: read the experts in VRAM, the share of the picks and the GPU's
clock before the tok/s. Two runs with the same hot set write the same text.

| | as it was | exact-size memory | and `KEYHOLE_IQ4` | and `KEYHOLE_KV16` |
|---|---|---|---|---|
| experts in VRAM | 2,891 | 3,013 | 3,355 | 3,646 |
| written, tok/s | 41.9 | 44.0 | 46.2 | 50.95, 49.97 |
| written picks from VRAM | 69.2% | 71.5% | 74.3% | 78.2% |
| picks stood in for | 5.4% | 5.2% | 4.6% | 3.7% |
| the prompt, tok/s | 111.0 | 111.8 | 117.1 | 117.4, 114.7 |
| GPU's clock, ms a token: the layers up to their picks | 9.94 | 9.97 | 8.51 | 8.42 |
| their shared and VRAM experts | 2.94 | 3.01 | 3.09 | 3.20 |
| idle until the CPU's sums | 8.77 | 7.54 | 7.81 | 5.81, 6.16 |
| the output | 1.24 | 1.24 | 1.24 | 1.24 |
| a token on the GPU's clock | 22.89 | 21.75 | 20.65 | 18.67, 19.02 |

(`a1-gate-base.txt`, `b1-own.txt`, `b2-speed-switches.txt`, `g2-last.txt`. In the third
column's run the CPU's experts read 39 us a call for the usual 22: something else ran on the
PC. Its two runs before the memory change wrote 45.95 and 47.99 tok/s at 3,026 and 3,224
experts; with both switches then, 48.25 and 47.57 at 3,318 and 3,516: `a2-speed.txt`,
`a3-speed-own.txt`.)

**What a token is with both switches** (the last column): 8.4 ms of the layers up to their
picks, 3.2 of the shared and VRAM experts, 5.8 to 6.2 idle until the CPU's sums (RAM's experts:
21.7% of the picks, 104 a token), 1.24 of the output, and about 1 ms outside the GPU's clock.

## Exact-size memory: 122 experts for every mode

**What was lost.** wgpu-hal sets gpu-alloc up so that a buffer under 32 MiB that is not
transient goes to its buddy allocator: a block of the next power of two, in a chunk of twice
the block (gpu-alloc 0.6.2, `allocator.rs` and `buddy.rs`; wgpu-hal 24.0.4,
`vulkan/adapter.rs`: `dedicated_threshold: 32 * mb`; read in the vendored sources).
`MemoryHints::Manual` sets the chunks' sizes only. It showed when the 4-bit copies of 22.5 and
16.9 MiB took 32 MiB each: 549 of the switch's 944 MB were gone, 3,026 experts in VRAM where
3,224 fit. Without any switch a router of 2.5 MiB took 4, a recurrent layer's state of 3 MiB
took 4, a batch's row of 10 MiB took 16: 381 MB by the list of buffers below.

**What was built.** `Gpu::own` makes a buffer as `Gpu::host` makes its own: a Vulkan buffer on
an allocation of exactly its size, handed to wgpu and zeroed there (wgpu takes a buffer it did
not make for written: `create_buffer_from_hal`, wgpu-core 24.0.5). `Gpu::storage` uses it for
a buffer of 1 to 32 MiB while the flag `Gpu::own` is set, and `Qwen4::open_with` sets the
flag for its load and clears it before it returns. gpt-oss never sets it.
- **Such memory is never freed** (wgpu frees the buffer, not the allocation). So it is only
  for buffers that live as long as the model: the rule stands at `Gpu::own`. The hot set's
  buffers, which the load drops and makes again when the budget shrinks, are made with wgpu's
  memory whatever their size. The flag was first left set after the load (main 1e8a03a):
  anything made later with the model's Gpu and dropped, as the vision encoder makes its
  buffers for every picture, would have kept its VRAM. Found by reading before the encoder
  was joined; main 39f168b clears it.
- **It gives 337 MB, 122 experts**, of the 381 MB of rounding: 13 MB are the 400 buffers under
  1 MiB, left with wgpu, and the 470 allocations of a buffer's own cost some 31 MB at the
  driver, about 65 KB each (the driver's figures are printed to 10 MB). The gates' load
  (context 64) uses 13.72 GB for 13.95.
- **The same bits**: `verify --still` f6619eb5c28cdb77; with moves 17824bbef4fa73ec and 88
  experts moved, the recorded count, because `--vram-gb 9` pins the gates' hot set at 3,255
  experts either way. (The repeat added the head's gate, `back` and the budget-of-8
  file.) Where nothing pins it the hot set is 122 larger and a run follows it, as it follows
  free VRAM already.

## `KEYHOLE_IQ4`: the two projections in 4 bits

With `KEYHOLE_IQ4=DIR` in the environment the engine reads `attn_qkv_gate` (36 layers) and
`attn_q` (12) from `DIR/blk.N.NAME.weight.bin`, the copies `lab/qwen4_lossy.py prep` made in
the file's own IQ4_NL layout (`$C/qwen-lossy/iq4`), and refuses a copy of another size. No
quantizer in the engine. Each projection is then two products into its one row: the copy's
rows with the IQ4_NL kernel, and with the Q8_0 kernel the few rows of the tensors beside it
(`ssm_beta_alpha`; `attn_k` and `attn_v`). `k::into` is a product's source with the place it
writes swapped, as `k::kv16` does it, so without the switch every source is the gated one; a
test splits a matrix into the two formats and wants each part's rows the bits of the whole.
No launcher passes the switch.

**Speed**: the table above. 944 MB less to read take 1.43 to 1.46 ms off the layers up to
their picks (9.94 and 9.97 to 8.51), where the study has 1.9 ms. Its figure took the IQ4_NL
product to read as many bytes a second as the Q8_0 one and said so; at the expert kernel's
rate it gave 1.4. By arithmetic, not timed kernel by kernel: if the two tensors' Q8_0
products read the 545 GB/s that the output matrix's does (675 MB in 1.24 ms), their IQ4_NL
products read about 465. The room is the study's: 342 experts (3,355 for 3,013).

**What it costs the output**, as the study measures it: exact routing, the hot set pinned,
the two kept exact replies followed for 250 tokens (`$E run $MFLASH $WARMQ PROMPT --ctx 32768
--ram-gb 24 --vram-gb 6.5 --follow $C/qwen-engine/lead-exact-TEXT-250.bin`; `a4-cost-iq4.txt`,
`a5-cost-both.txt`). The same most likely token of 249 positions, and the mean KL:

| | the code reply | the prose reply |
|---|---|---|
| `KEYHOLE_IQ4` | 241, 2.69e-2 | 242, 9.02e-3 |
| `KEYHOLE_IQ4` and `KEYHOLE_KV16` | 241, 2.87e-2 | 245, 9.17e-3 |
| for scale, from the records: `KEYHOLE_KV16` alone | 245, 5.21e-3 | 242, 3.70e-3 |
| never waiting itself | 240 to 244, 1.5e-2 | 233, 2.7e-2 |

- **The engine computes what the study measured**: its row for the two tensors on the prose
  reply is 9.3e-3 and 97.2%.
- **On the code reply the switch is further from exact than the study's one engine text
  said**: 2.7e-2, where never waiting itself is 1.5e-2. The study's own code text (code read
  as text) had 6.8e-2.
- `KEYHOLE_KV16` adds nothing to it that these 500 positions show.

**With both switches, what the model then does** (once each):
- The scripted session, the full form of eight requests (`KEYHOLE_IQ4=... KEYHOLE_KV16=1
  bash lab/session.sh qwen session OUT`; `e1-session-both.txt`): **one reply ran to its limit
  without a call** (the third, 384 tokens), as in three of the five sessions without the
  switches (0, 0, 1, 1, 1). 1,054 tokens at 36.1 tok/s, the eight replies at 32.4 to 43.6;
  reading 42.5 s, writing 29.2 s. VRAM held 3,646 experts.
- The five developer tasks as `results/client.md` ran them (`dev.json` 0, 2, 3, 4, 5, effort
  low, temperature 1, one sample each; `KEYHOLE_TEMPERATURE=1 KEYHOLE_IQ4=... KEYHOLE_KV16=1
  PY=python bash lab/serve-tasks.sh ...`, then `lab/tasks.py chat-score`;
  `f1-tasks-both.jsonl`): **5 of 5 solved**, none cut off or malformed, 2,982 tokens, 16.4 s a
  task without the restore (without the switches: 5 of 5, 3,487 tokens, 21.2 s).

## The output matrix in two steps: measured, not built

The study's third recommendation: the scores from a 4-bit copy, then the stored rows of the
best candidates. The server draws from the 20 most likely tokens (top_k 20, then top_p 0.95
among them: `sampling.rs`), so a draw is exact when the 20 best scores are the stored
matrix's, of its 20 best tokens. `lab/qwen4_outrows.py` computes every token's score from the
IQ4_NL copy on the last residuals of the exact passes the study kept (1,051 positions: the
prose reply 251, code read as text 400, Wikipedia 400) and holds them against the kept
logits (one rig job; `c1-outrows.txt`).

| over 1,051 positions | median | 99% | most |
|---|---|---|---|
| the largest error of a 4-bit score at a position, logits | 0.98 | 2.12 | 2.58 |
| the same, of the size of the output's input h | 0.0058 | 0.0099 | 0.0133 |
| root mean square error of a position's scores | 0.18 | 0.25 | 0.28 |
| the exact first token's lead over the second, logits | 4.2 | 15.5 | 19.5 |
| its lead over the 20th | 10.9 | 20.7 | 27.4 |
| the 4-bit rank of the exact most likely token | 1 | 3 | 7 |
| candidates by 4-bit rank that make the 20 best exact | 22 | 32 | 66 |

- **No count of candidates is safe by argument.** The 20 best lie half a logit apart on
  average and the tokens behind them closer, and a 4-bit score is off by 1 to 2.6 logits
  somewhere at every position. By observation 66 candidates were enough everywhere.
- **A rule that is exact given a bound E on the error**: compute again every token whose
  4-bit score is within E of the 20th best exact score found so far. No token left out can
  then be among the exact 20, and none left out scores above the 20th. Rows it takes a token:

  | E | the 20 best: mean, 99%, most | the most likely token alone: mean, most |
  |---|---|---|
  | the largest error seen, 0.0133 of the size of h | 80, 281, 818 | 3, 161 |
  | 1.5 times it | 183, 893, 2,980 | 7, 676 |
  | twice it | 430, 2,523, 8,040 | 16, 2,116 |
  | three times it | 2,365, 14,240, 32,320 | 100, 11,120 |

- **The bound can only be the measured one with a factor.** The bound that holds by proof is
  the size of a row's error times the size of h. For a typical row that is the root mean
  square error times the square root of 2,560, some 9 logits: three to four times the largest
  error seen, thousands of rows a token by the table. (Arithmetic on the measured error; the
  rows' own sizes were not measured.)
- **What it would buy**, by arithmetic on this pass's rates: the output 1.24 to about 0.77 ms,
  and 318 MB of VRAM, 115 experts, 0.4 ms; less the CPU's rows. About 0.75 ms: 44.0 to some
  45.5 tok/s. **What it would cost**: 675 MB of RAM for the stored rows, a CPU step on every
  token's path in the step, the short run and the batch's last position, and as a default
  every gate: `verify`, `back`, `mtp` and `against` hash or compare the whole logits.
- Not built: 3% for the most code of the pieces, exact only by a measured
  bound.

## A batch's size: 1,024 stays

A batch's rows are 34 buffers of `--batch` positions, 620 MB at 1,024 (the list below), and
a written token uses one position of them. Smaller batches, the same bits, no switch
(`g1-batch.txt`; 1,024 is `b1-own.txt`):

| `--batch` | experts in VRAM | the prompt of 1,354 tokens | experts moved by it | its reads waited for, a token | written, tok/s | written picks from VRAM |
|---|---|---|---|---|---|---|
| 1,024 | 3,013 | 12.1 s, 111.8 tok/s | 3,395 | 2.8 | 44.0 | 71.5% |
| 512 | 3,129 | 17.4 s, 77.9 tok/s | 4,704 | 6.6 | 42.3 | 72.3% |
| 256 | 3,186 | 21.2 s, 63.7 tok/s | 6,483 | 10.7 | 44.3 | 73.9% |

116 and 173 more experts are 0.4 and 0.6 ms of a written token by the second pass's rule,
which these runs' tok/s do not show beside their texts; the prompt takes 5.3 and 9.1 s
longer. A reply would have to be 13,000 tokens long for the 512 to pay. The longer read (the
2,743-token text) was not run: the short one decides it.

## What VRAM holds, by kind

By reading: `vram.py` lists the buffers `Qwen4::open_with` makes with the sizes of the
model's tensor listing (`$C/qwen4exp-tensors.txt`), at `--ctx 32768`, batches of up to 1,024,
no head, no switch (`d1-vram.txt`; with both switches `d2-vram-both.txt`). No rig.

| kind | buffers | MB | in wgpu's blocks, as it was | behind a switch |
|---|---|---|---|---|
| the routed experts in VRAM, 3,013 | 48 | 8,330.3 | 8,330.3 | |
| `attn_qkv_gate` with `ssm_beta_alpha` (Q8_0) | 36 | 1,613.7 | 1,613.7 | `KEYHOLE_IQ4`: 849.3 and 9.4 |
| keys and values of the context | 24 | 1,610.6 | 1,610.6 | `KEYHOLE_KV16`: 805.3 |
| the output matrix (Q8_0) | 1 | 675.4 | 675.4 | |
| a batch's rows, 1,024 positions | 34 | 619.9 | 703.3 | |
| `ssm_out` (Q8_0) | 36 | 601.6 | 604.0 | |
| `attn_q`, `attn_k`, `attn_v` (Q8_0) | 12 | 434.5 | 434.5 | `KEYHOLE_IQ4`: 212.3 and 33.4 |
| the mixers `hc_attn_*` (Q8_0) | 96 | 336.3 | 402.7 | |
| the shared experts (Q8_0) | 96 | 250.7 | 302.0 | |
| `attn_output` (Q8_0) | 12 | 200.5 | 201.3 | |
| the mixers `hc_ffn_*` (IQ4_NL) | 96 | 178.1 | 201.3 | |
| the routers (bf16) | 48 | 126.1 | 201.3 | |
| the recurrent layers' state and the n-gram layer's history | 73 | 118.0 | 156.2 | |
| the indexer's keys: the raw ring and the pooled keys | 24 | 56.6 | 62.9 | |
| the indexer's projections (bf16) | 12 | 39.3 | 50.3 | |
| the n-gram layer's projections (IQ4_NL) | 1 | 18.4 | 33.6 | |
| a step's and a short run's outputs, the long batch's lists | 9 | 10.7 | 11.7 | |
| norms and small weights | 291 | 10.3 | 16.4 | |
| the rotation table | 1 | 8.4 | 8.4 | |
| the output mixer (IQ4_NL) | 2 | 3.7 | 4.2 | |
| all but the routed experts | 952 | 6,913.0 | 7,294.0 | both switches: 5,164.0 |

- **Against the driver**: with the experts the buffers are 15.243 GB and the driver says
  15.36 used: some 104 MB more (73 before the memory change). Named: 13 MB of rounding left
  under 1 MiB; some 31 MB for the 470 allocations of a buffer's own. Not split by
  reading: the unused halves of the buddy chunks (at most 32 MiB), the 130 large
  allocations' granularity, and what wgpu and the driver keep for the process.
- **500 MB are kept free** (`MARGIN`), the room of 181 experts, so that Windows does not move
  the process's memory into RAM.
- **What is there to take next, by this list.** The two largest kinds have their switches.
  Then the output matrix (above: not worth it). Then a batch's rows: a smaller batch does not
  pay (above), but the rows of the linear attention, of the attention and of the n-gram layer
  are never in use in the same layer and could share memory, some 240 MB (87 experts). That
  is unverified: it needs a look at what the long batch's scratch borrows, and was not
  started. The fixed weights that are left (`ssm_out`, the mixers, the shared experts,
  `attn_output`: 1.57 GB) are the ones the lossy study says not to touch.

## Not done, not checked (the third pass)

- **Every number is one run**; the two runs with both switches are 49.97 and 50.95 tok/s.
- **`KEYHOLE_IQ4`** is measured on 500 positions under exact routing, one session, five
  tasks, and the code reply. Not with it on: `--head`, the context going back, contexts other
  than 32,768, a long session, text of more than 250 tokens.
- **Exact-size memory**: the path where the hot set is made again because the budget shrank
  during a load was not provoked; a picture encoded on the model's Gpu was not run.
- **The IQ4_NL product's rate** on these shapes is arithmetic from the layers' clock, not a
  kernel timed alone.
- **The output matrix's rows** were counted in the lab on kept exact passes; nothing of it is
  in the engine, and the CPU's time for the rows is an estimate.
- **The longer read at a smaller batch**, and the rows' shared memory: not run, not started.
- No control was run.

# The fourth pass: the context's positions take VRAM only as the context fills

A study of 2026-11-26. VRAM is shared
between the experts and what a context's positions need, and that room was taken for the
whole context at load, while a session fills its context slowly. Outputs are in
`results/cache/qwen-grow/` (not shipped) (a* the layout, b* the steps' gates, c* the
crossing against main's build, d* the gain, e* the restart, f* the last gate; `run.sh` and
`restart.sh` hold every engine run's command). Every number is one run. "Main's build" is
`$MAIN/engine/target/release/keyhole-engine.exe` as it stood at 17:32.

**In short:**
- **The experts live in the keys' and values' buffers, in the part the context has not
  reached.** Of the 52 KB a position, 49 KB are the keys and values of the twelve attention
  layers, 24 buffers; an expert is exactly 1,350 positions of one of them. Each buffer now
  also holds the VRAM experts of two MoE layers. The load fills every slot the budget allows;
  every 1,350 positions the keys reach one more slot and each buffer gives up an expert.
- **Experts in VRAM at load: 3,537 for 2,397 at `--ctx 65536`, 3,470 for 1,165 at `131072`.**
  The code reply is written at 44.1 tok/s for 41.3 and at 44.4 for 36.6: a large context
  costs what it holds, not what it could hold.
- **A step takes 1 ms** (0.9 to 1.3 with the GPU's part waited for; 24 experts leave VRAM and
  24 move to other slots), once in 1,350 positions. Nothing is allocated or freed after the
  load, no kernel and no bind group changes.
- **The same bits**: the gates as they were, and a run that crosses two steps against main's
  build, 931 lines of hashes alike. When experts leave, the hash follows the hot set as it
  does with moves, and the picks and the KL do not move.

## The design, and the one that was dropped

The first sketch was buffers for the positions that grow by a copy, and layers' buffers of
experts that shrink. Priced by reading: Vulkan cannot shrink an allocation, so each layer's
buffer would be made again and its experts copied, 8 to 10 GB a step, and memory would be
allocated and freed while the engine runs under a budget that the driver can lower.

What is built needs none of it, because of three things the code already had:
- the kernels file keys and values by position from their buffer's first byte, and read an
  expert at slot x 2,764,800 bytes from its buffer's first byte, and none asks a buffer's
  length;
- the router's picks sum a position's experts in the order of the picks, so the number of a
  slot never reaches the bits;
- an expert is 2,764,800 bytes and a position's keys in one buffer 2,048: 1,350 positions.

So `open_with` makes 24 buffers. Each holds one attention layer's keys (or its values), and
from slot `first` on the VRAM experts of two MoE layers, dealt out by how many experts they
hold (the layer with most beside the one with fewest: 120 to 132 experts a buffer at a hot
set of 3,100, where the keys of 131,072 positions take 97 slots). `first` starts at what one
batch's keys reach. Before a run files its positions, `make_room` moves `first` to where
their keys reach. In each buffer the least worthy experts leave VRAM, as many as then have
no slot (least used lately as the moves rank them, then the warm-up's count, then the higher
number, which is `plan`'s order), and those that stay below the keys' reach are copied to the
free slots above it through one expert's room (wgpu copies between two buffers only). The
leavers are read back into RAM as a move's are, not waited for.

- **The budget cannot be crossed at a step**: the buffers are as the load made them. The rule
  at `Gpu::own` and wgpu's rounding do not come into it (the buffers are wgpu's, hundreds of
  MB each, as the layers' buffers of experts were; the one expert's room is memory of its
  own and lives as long as the model).
- **`KEYHOLE_KV16`**: the keys' bytes are taken as they are at load, so with the switch an
  expert is 2,700 positions and nothing else differs.
- **A pinned hot set stays pinned.** Where `--vram-gb` asks for fewer experts than fit, the
  room left becomes free slots for them to move to, as far as a full context's keys reach.
  The first build lacked this, and its pinned gate lost 72 experts while VRAM had 1.5 GB free.
- **The context going back** (`rewind`): the room is not given back, and the context fills it
  again. Never waiting, `restart` puts `first` and the experts back to what the mode found.
- **At a full context** VRAM holds what main's load holds, less a slot's rounding: 2,385 for
  2,397 at 65,536, 1,142 for 1,165 at 131,072, 3,624 for 3,646 with both switches at 32,768.
- **Not shared, at full size as before**: the indexer's pooled keys, the rotation table and
  the scores' buffer (2.8 KB a position, 5% of it), and the head's own cache.
- **What guards the one failure that would not show.** The kernels check no index, so keys
  filed without room would overwrite experts in silence. Every run asserts on the CPU that
  its last position's keys lie below `first` (`has_room`, in `step_inner`, `piece` and
  `time_gpu`, at the line that writes the run's place; it reckons in bytes and knows nothing
  of how the room was made), `make_room` asserts that no expert is left below it, and
  `restart` the same. No GPU read is in any of them.

## The bits

`run.sh NAME` in a rig job; `verify` is the gate of `results/README.md` with `--vram-gb 9`.

| run | what happens | result |
|---|---|---|
| `still` | context 64: the keys never leave slot 0 | f6619eb5c28cdb77, all 2,208 picks, KL 1.3e-9 |
| `still-steps` | `--ctx 32768`, a position counted 100 times: the keys reach slots 2, 3 and 4, 24 experts move at each, none leaves | f6619eb5c28cdb77 |
| `moves` | the gate with moves | 17824bbef4fa73ec, 88 moved |
| `back` | the context going back | 2ccb92608d152a86, the same bits at 9 of 9 rows |
| `still-leave` | as `still-steps` with no pin (3,802 experts): 24 leave and 24 move at each slot | all 2,208 picks, KL 1.3e-9, c64f734e60aa2b01 |
| `still-full` | a position counted 1,000 times: the context is full at the 33rd token, 576 experts have left | all 2,208 picks, KL 1.3e-9, d498a10b7bc6f51f |
| `cross` | the encyclopedia's text, 2,743 tokens in pieces of 256 and 8 written, `--ctx 65536 --vram-gb 5.5 --still`: the keys reach slots 2 and 3; main's build against this one | the traces (`KEYHOLE_TRACE`) alike in all 931 lines but for the hash of the slot numbers: every layer's h', picks and sums of 11 pieces and 8 steps, and the logits |
| `restart.sh` | a server never waiting, batches of 16, a position counted 100 times; one request twice at temperature 0, the second with `keyhole_restart` | 216 experts leave in the first; 6,065 experts read back in 3.69 s; the same nine steps and the same text (80 tokens) |

The gates' 46 tokens reach no slot, so `verify` takes `--ctx N`, and `KEYHOLE_ROOM_X=X` in the
environment counts a position X times for the room. Nothing else reads it.

## The gain

The code reply as the launcher runs it (`run.sh code --ctx N`: the prompt of 1,354 tokens, 100
written, `--batch 1024 --ram-gb 24 --no-wait 0`, `KEYHOLE_TIMES=1`), main's build and this
one, one run each (`d2-code-main.txt`, `d3-code-mine.txt`, `d4-lean-32768.txt`). The budget
read 15.86 GB. Never waiting, a run with another hot set writes another text: read the
experts, the shares and the GPU's clock before the tok/s.

| | 65,536: main | this build | 131,072: main | this build | 32,768, `KEYHOLE_IQ4` and `KEYHOLE_KV16`: main | this build |
|---|---|---|---|---|---|---|
| experts in VRAM at load | 2,397 | 3,537 | 1,165 | 3,470 | 3,646 | 3,912 |
| of them, those that leave as the context fills | | 1,152 | | 2,328 | | 288 |
| written, tok/s | 41.3 | 44.1 | 36.6 | 44.4 | 47.9 | 49.9 |
| written picks from VRAM | 66.2% | 73.8% | 49.8% | 74.5% | 75.8% | 77.8% |
| picks stood in for | 5.5% | 4.4% | 6.8% | 4.3% | 4.0% | 3.7% |
| the prompt, tok/s | 105.4 | 109.4 | 104.8 | 104.1 | 103.0 | 115.5 |
| GPU's clock, ms a token: idle until the CPU's sums | 9.09 | 7.34 | 12.70 | 7.16 | 7.03 | 6.10 |
| a token on the GPU's clock | 23.20 | 21.68 | 26.37 | 21.51 | 19.91 | 19.04 |

- **The prompt of 1,354 tokens crosses the first slot** (1,350 positions), so each run of this
  build took one step before its reply: 24 experts left, 24 moved, 1.2 ms.
- **A step while a reply is written, never waiting** (`run.sh code-x --ctx 65536`, a position
  counted 27 times, `d5-full-codex.txt`): at the 47th and the 97th written token, 24 experts
  left and 24 moved in 0.9 ms each with the GPU's part; the 100 tokens were written at 43.8
  tok/s. A step of seven slots at once (a piece of 330 positions counted 27 times): 168 left,
  165 moved, 4.4 ms. Not waited for, a step takes 0.4 to 0.7 ms of the CPU (the server's
  lines). The leavers' reads, 66 MB a step, were not timed apart.
- **Over the real sessions**, by arithmetic on the server's lines (the context held when
  each reply ended, weighted by the tokens written; the room never given back within a
  process): session 4 would have had 280 more experts than a full context of 32,768 holds;
  sessions 5 and 6, at 65,536, 625 and 613 more. At 131,072 the three would have had 2,030,
  1,800 and 1,790 more, where main holds 1,165. By the second pass's table an expert is
  worth 0.21 ms a token for every 100 above 2,100 and 0.39 below: about 1.3 ms of a session's
  31 ms at 65,536. No session was run.

## A batch's rows: priced, not taken

The third pass's list has a batch's rows at 620 MB and reads that some 240 MB of them could
share memory. Priced by reading, with no run; neither way was built.

- **What they are**: 34 buffers of `--batch` positions, 605,360 bytes a position (619.9 MB at
  1,024, the list's figure buffer by buffer). A written token uses one position of each.
- **Rows sharing a buffer**: 222 MB, 80 experts, at 32,768 (231 MB, 83, from 65,536 on: the
  scores' row grows with the context). Three buffers for nine, each set never bound in one
  dispatch and never alive in the same part of a layer: `p`, `qkv` and `ple_out`; `u`,
  `scores`, `att` and `act_experts`; `o` and `q`. Not all of the 240 MB is free: `ple_cs`
  outlives the run (`take_back` reads it), and `ple_in` is written before layer 0 and read at
  layer 1.
- **Experts in the part of the rows a run does not use**: about 100 to 110 at best. A layer's
  experts lie in the one buffer its kernels bind, so the rows would become ranges of the
  shared buffers, and wgpu refuses a buffer that one dispatch both reads and writes: the
  rows bound beside a layer's experts (`hm`, `act_experts`, `n`, `g_up`, `moe_gpu`, `routed`)
  or beside keys and values (`qkv`, `q`, `att`, `chosen`), 243 of the 620 MB, can hold none.
  It would turn every bind group that names one of the other rows into a range, and every
  piece of more than some 64 positions would make those experts leave and return (280 MB
  read back into RAM and sent up again).
- **Why neither**: by this pass's runs 100 experts above 2,400 are 0.13 ms of a token and 0.7
  points of its picks, by the second pass's rate 0.35 ms. So 80 experts are 0.1 to 0.3 ms of
  21.7, which no run shows beside what the text moves. And a liveness misread would hide in
  a long piece, where the scratch `p` would share with `qkv`: there bits cannot be held
  against each other, and only picks and KL stand guard. Half a percent is not worth a
  silent risk in the prompt's path.

## Not done, not checked (the fourth pass)

- **Every number is one run.** The two runs of this build at 65,536 held the same hot set
  and agree (21.65 and 21.68 ms on the GPU's clock); the first one's tok/s line was lost to
  a filter of mine and the run was repeated.
- **Giving the room back when the context goes back**, and filling the freed slots again:
  not built. A new conversation in the same process keeps the hot set of the longest context
  before it (never fewer experts than main holds). By the session arithmetic above it would
  add some 60 experts on average to the two sessions that held a second conversation.
- **A real context filled to its end** was not run: the full context is the gate's with a
  position counted 1,000 times (`still-full`), and the largest real context here is 2,751
  positions (`cross`).
- **The head** (`--head`) was not run with the shared buffers; its own cache is not shared.
- **A session**, `engine against`, the budget-of-8 gate, the gate as a batch, a picture in the
  prompt: not run. The picture's path files its positions through the same two functions.
- **The restart's time before this work** on the same two requests was not measured, so what
  the 216 leavers and their movers add to its 3.69 s is not known apart.
- **`status.ps1` shows the load's count** of experts in VRAM, which now falls as the context
  fills; the server's load lines say how many leave, and a step's line says each time.
- **`launch.ps1`'s comment** on what a context of 131,072 costs (893 experts) is main's
  figure of before; I left the launchers alone.
- No control was run.

# The fifth pass: the drive under a written token, and the moves' leavers taken back from VRAM

A study of 2026-11-28. The question: the next gain for the default mode (never waiting, the
4-bit file) that keeps every bit, on written tokens at contexts of 32,768 and 131,072 or on
short reads (100 to 500 tokens after a kept prefix); and first, where a token's time goes today
by the engine's own clocks. Outputs are in `results/cache/tokens/` (not shipped) (p* the profile,
a* the code reply without and with, the arms in turn in one job, s* the scripted session, g* the
gates; `code.sh`, `ab.sh` and `gates.sh` hold every engine run's command). Every number is one
run.

**In short:**
- **A written token** (the code reply, 200 tokens after the code prompt, a context of 32,768,
  the launchers' flags): 24.1 ms on the CPU's clock. The GPU's layers up to their picks take
  10.0 ms on its own clock, the CPU's experts that RAM holds 6.8 (44.5 us an expert, where
  RAM's floor is 44.0), **waiting for reads 2.6**, the moves 1.0, the token's rows 0.7. In the
  scripted session a token is 32.5 ms, of which waiting for reads 7.2.
- **The drive is what a token that never waits waits for.** It is busy 96% of the writing time,
  with 6 to 8 reads in flight 92% of it, for 31.8 experts read ahead a token (89 MB). **A quarter
  of them are the moves' leavers**: 7.9 a token leave VRAM and were read back from the SSD, while
  their bytes were in VRAM.
- **Built, on by default: each leaver comes back into RAM from VRAM.** The GPU copies it into
  mapped RAM before the incoming expert takes its slot; the CPU puts it into its place in RAM,
  back in the file's layout, while it waits for the next token's picks. It takes the slot that
  its read would have taken, at the same call, so RAM holds the same experts with the same bytes:
  the same text in every pair of runs, and every gate's hash.
- **Written, without and with** (`KEYHOLE_BACK=0` reads the leavers from the file as before):
  the code reply at 32,768 37.5 and 39.8 tok/s for 41.4 and 42.9; at 131,072 36.9 and 37.1 for
  39.9; the scripted session at 32,768 30.9 for 33.6, and at 131,072 its first three replies, the
  same 534 tokens, 26.5 for 28.6. A token waits for reads 1.2 to 2.5 ms where it waited 3.0 to 4.4
  on the code reply, and 4.6 for 7.2 in the session at 32,768.
- **A short read is the drive's.** A piece of 330 positions takes 4.8 s, and the drive is busy
  4.1 s of it, at 8 reads in flight 96% of that time: a perfect overlap of everything else
  would give 14%, and the bytes are those that exact routing reads. Nothing was built for it.

## A written token, part by part (main as it was)

`bash rig.sh tokens 170 bash results/cache/tokens/code.sh p1 200 32768 131072` (`p1.txt`): the
code reply, 200 tokens written after the code prompt of 1,354, `--batch 1024 --ram-gb 24 --no-wait
0`, `KEYHOLE_SPARE_GB=1.2 KEYHOLE_TIMES=1`; 3,284 experts in VRAM at load (3,184 at 131,072). ms a
written token:

| on the CPU's clock | 32,768 | 131,072 |
|---|---|---|
| encoding and submitting | 4.26 | 4.36 |
| idle until the picks (the GPU's layers up to them: 9.96 and 9.95 on its clock) | 7.46 | 7.29 |
| the experts that are there (26 and 25 us a call, 44.5 and 44.7 us an expert) | 6.76 | 7.04 |
| **waiting for reads** | **2.59** | **3.15** |
| the experts read, the sums, the event; asking the store | 0.75 | 0.78 |
| the token's rows (the n-gram rows wait behind the drive's line) | 0.71 | 0.63 |
| the moves (behind the output, 1.24 ms on the GPU's clock) | 0.97 | 0.97 |
| the read-ahead, the first submission, the logits, outside the engine | 0.63 | 0.67 |
| a token | 24.13 | 24.85 |

On the GPU's clock the same token is 23.56 ms: its layers up to their picks 9.96, their shared
and VRAM experts 3.05, idle until the CPU's sums 9.31, the output 1.24. The scripted session's
replies 1 to 7 (`s1-off.server.log`, the session's own line before its last prompt): 32.47 ms a
token, of which the experts that are there 10.13 (VRAM held 36 to 68% of the picks, reply by
reply), **waiting for reads 7.22**, encoding 4.68, idle until the picks 6.51, the rows 1.16.

What each part leaves to gain, by the records and this profile:
- **The GPU's layers up to their picks, 10.0 ms**: four passes over the kernels; the second
  pass's verdict, 0.3 to 0.6 ms left above the memory's floor, is 1 to 2%.
- **The CPU's experts, 6.8 ms**: at RAM's floor, 44.5 us an expert for 44.0 by the bus (the
  second pass). Pinned threads, prefetches and large pages were measured or priced there; the
  processor's cache as a tier is in `docs/negative-results.md`.
- **The layer's GPU and CPU work side by side**: a layer's input is the sum of the layer before,
  so a layer's picks wait for the CPU's part of the one before; what can run beside it already
  does (the VRAM experts beside RAM's, the next layer's commands submitted before the CPU's part).
- **Fewer synchronisations**: the hand-off is 29 us a layer, of which the mechanism's own round
  trip is 10 (the second pass); 1.4 ms a token, and nothing found to take.
- **Waiting for reads, 2.6 ms here and 7.2 in the session**, and the rows' 0.7 behind it: the
  drive's (next).

## The drive under a written token

`python -I ssdprobe/ssdlog.py results/cache/tokens/p1-32768.ssd` (the same run's `KEYHOLE_SSD_LOG`):

| the 200 written tokens | |
|---|---|
| a token by the log; the drive busy | 24.62 ms; 96% of it, at 3.76 GB/s |
| reads in flight, share of the time: none, 1 to 5, 6 to 8 | 4%, 4%, 92% |
| experts a token: asked for now; read ahead | 0.41; 31.8 (89 MB) |
| of those read ahead: the moves' leavers (1,588 moves in 200 tokens) | 7.9 |
| the others: what was wanted and stood in for (23.9 picks a token), read behind | 23.9 |
| waits a token, ms waited | 1.04, 2.59 |
| for an expert asked for now: a token, ms each | 0.41, 2.47 (0.42 until a thread had it, 2.04 in the drive) |
| for experts on their way: a token, ms each | 0.62, 2.50 |
| a read ahead, queued to taken | 18.7 ms on average |

So never waiting, a token waits for the drive's line: what it asks for now finds all 8 threads at
work in 98% of the cases, behind 88 reads, and what it picks that was read ahead is often still in
that line. A quarter of the line is the leavers: a step's moves take up to 8 experts out of VRAM
(`trade`) and read each back into RAM (`left`), into the room the incoming one left there. Their
bytes are in VRAM until the incoming expert's copy lands in their slot.

## Built: the leavers come back from VRAM

- **The GPU's part** (`trade`): before each incoming expert's copy into its slot, the leaver's
  bytes, as VRAM holds them, are copied from that slot into memory in RAM that the CPU reads
  (`Back`: 16 experts' room, 44 MB, `Gpu::host` with the CPU's cache), in the same submission,
  and an event follows the last copy of the call.
- **The store's part** (`Store::prefetch_from`): at the next run, where the leavers' reads were
  asked for, each takes the slot its read would have taken, counted as that read ahead would
  be, and is held and on its way from then on; its bytes come from that memory instead of the
  file, once the event says they are there. RAM after the same calls is what it was, slot by
  slot.
- **The CPU's part** (`cpu_part`, `Store::copy_some`): while it waits for a layer's picks, the CPU
  puts the leavers into their places, 8,192 blocks at a time (147 KB, a few us), back in the
  file's layout (`mxfp4::join_streamed`, the inverse of `split`, with a test), with stores that
  bypass the caches. Whatever needs a leaver before that (a pick, a slot that makes room,
  `restore`) puts it in place first; `trade` puts the last ones in place before the memory takes
  the next.
- The gates' hashes stay because nothing a kernel or the CPU computes changes: the same experts
  in the same places with the same bytes. The written text is the same in every pair below
  (one distinct list of the 200 tokens in each job; the session's 15 messages the same).

**What it gives** (the arms in turn in one job each, the same tokens in every arm; ms a token on
the CPU's clock):

| the code reply, 200 tokens | 32,768: without | with | 131,072: without | with |
|---|---|---|---|---|
| written, tok/s | 39.79 (a1), 37.49 (a2) | 42.94, 41.36 (a2) | 37.08, 36.92 (a3) | 39.86 (a3) |
| a token, ms | 24.72, 25.99 | 22.81, 23.67 | 26.49, 26.61 | 24.57 |
| waiting for reads | 3.00, 3.97 | 1.16, 1.46 | 4.24, 4.35 | 2.48 |
| the rows | 0.83, 1.04 | 0.44, 0.54 | 1.03, 0.98 | 0.53 |
| the experts that are there (us an expert) | 6.80 (44.9), 6.82 (45.0) | 6.72 (44.3), 7.13 (45.4) | 7.13 (45.3), 7.16 (45.3) | 7.10 (45.6) |
| of the idle until the picks, putting the leavers in place | | 1.43, 1.43 | | 1.51 |
| on the GPU's clock: idle until the CPU's sums | 9.93, 11.14 | 7.62, 8.49 | 11.70, 11.83 | 9.46 |

| the scripted session (8 requests, the same 15 messages in each pair) | without | with |
|---|---|---|
| 32,768 (3,538 experts in VRAM at both loads): written, tok/s; reply by reply | 30.9; 27.2, 27.0, 32.2, 28.6, 32.6, 32.3, 32.0, 36.4 | 33.6; 29.1, 31.1, 35.1, 31.1, 36.1, 35.3, 34.6, 38.1 |
| a token over replies 1 to 7, ms; waiting for reads; the rows | 32.47; 7.22; 1.16 | 29.65; 4.58; 0.78 |
| the prompts read, s | 54.3 | 53.4 |

At 131,072, as the launchers run it, the two loads held 3,438 and 3,411 experts, so the texts
parted at the fourth reply (`s2-*`, 10 of 15 messages the same): the first three replies, the same
534 tokens, were written at 26.5 tok/s without and 28.6 with; the engine's line over replies 1 to 7,
on texts that differ from the fourth on, 37.85 ms a token for 35.53, waiting for reads 10.15 for
8.06. **Not to be trusted:** the same session with the hot set pinned at 9 GB (`s3-*`, the same 15
messages both ways) gave 25.3 tok/s without and 28.3 with, but the run without lay wholly in the
half hour when a download of 76 GB wrote to the drive at some 45 MB/s, and the run with mostly
before it; it was not repeated.

```
bash $MAIN/rig.sh tokens 170 bash results/cache/tokens/ab.sh results/cache/tokens/a2 200 32768 X=1 KEYHOLE_BACK=0 X=1
bash $MAIN/rig.sh tokens 170 bash results/cache/tokens/ab.sh results/cache/tokens/a3 200 131072 KEYHOLE_BACK=0 X=1 KEYHOLE_BACK=0
[KEYHOLE_BACK=0] KEYHOLE_TIMES=1 KEYHOLE_TURNS=1 WHO=tokens bash lab/session.sh qwen session results/cache/tokens/s1-[off|on]
[KEYHOLE_BACK=0] KEYHOLE_TIMES=1 KEYHOLE_TURNS=1 bash $MAIN/rig.sh tokens 170 $PYCPU -I lab/session.py session $E results/cache/tokens/s2-[off|on] $MFLASH $WARMQ --ctx 131072 --ram-gb 24 --no-wait 0 [--vram-gb 9: s3-*]
```

- **The runs without vary with the drive** (3.0 to 4.4 ms of waits for the same tokens); with
  the leavers off it, a token waits 1.2 to 2.5 ms. The other parts stay within 0.4 ms.
- **What it costs**: 44 MB of RAM mapped for the copies; 22 MB a token over PCIe from VRAM,
  behind the output (the GPU's clock shows no part longer: the output 1.24 ms, the layers up to
  their picks 9.97); 1.4 to 1.6 ms a token of the CPU's main thread inside its wait for the
  picks, which did not grow (7.36 to 7.75 ms with, 7.15 to 7.40 without).
- **Tried on the way and replaced: the join with ordinary stores** (`a1`): the code reply wrote
  41.40 tok/s for 39.79, but the CPU's experts took 47.2 us an expert for 44.9, and encoding 4.72
  ms for 4.37: the joined lines went to memory, and out of the main thread's caches, while the
  next layers computed. With stores that bypass the caches, 44.3 and 4.40 (`a2`'s first run).

**The gates** (`g1.txt`, `g2.txt`): `verify --vram-gb 9 --still` f6619eb5c28cdb77 (3,255 experts in
VRAM, all 2,208 picks, KL 1.3e-9); with moves 17824bbef4fa73ec, 88 moved and 86 of them taken back
from VRAM's copies, so exact mode's CPU computed those experts later from the copied bytes, with
the same hash; the budget of 8 0887f49479e0968f, all 2,352 picks; `back --at 40` 2ccb92608d152a86,
the same bits at 9 of 9 rows; `servecheck` 27 of 27; `cargo test` 124 passed (the join's test
among them).

## A short read, part by part

The code prompt's last piece of 330 positions, after a piece of 1,024 (`p1.txt`; the drive's log
split at the pieces' ends, `python -I ssdprobe/ssdlog.py results/cache/tokens/a2-2.ssd --at 19.70
29.867 34.807`):

| a piece of 330 | |
|---|---|
| ms a layer: until the picks are read; the moves and the shared expert; the CPU's experts with the drive's waits | 23.5; 0.9; 71.6 (96 ms, 4.8 s the piece) |
| the drive: experts read; bytes | 5,460; 15.1 GB |
| the drive busy; its rate then; 8 reads in flight | 4.12 s of 4.8 (86%); 3.66 GB/s; 96% of that time |
| the main thread waited for it | 2.12 s in 250 waits |

The piece of 1,024 before it took 10.2 s, the drive busy 10.1 s of it (99%) at 3.54 GB/s. A short
piece picks a few hundred experts a layer, and those RAM lacks are read whatever computes them,
since a prompt is routed exactly; RAM's contents decide which, and a change there is a change of
what the reply then finds and stands in for. What is left to take is the drive's idle 14% of a
piece, at most, and its rate at 8 reads in flight (3.7 GB/s here; alone 4.4 to 4.7, and 4.8 at
12 to 32: `results/qwen-served.md`). 15% would need both, and the overlap perfect. Not built: a
deeper line of reads for pieces alone (a waited read takes 2.3 ms at 12 in flight for 1.7 at 8,
which a written token pays).

## Not done, not checked (the fifth pass)

- **Every number is one run**; the code reply's pairs were run in turn in one job, the sessions in
  two jobs back to back.
- **A context filled past 6,000 positions**: the runs at 131,072 hold 1,554 positions (the code
  reply) and 5,900 (the session).
- **The drafting head with the leavers from VRAM** (`trade` with `each`): built for it, not run;
  nor `engine mtp`.
- **Exact mode's speed** with it (exact moves 2 a token; the gate with moves took 86 experts back
  from VRAM's copies, with the right hash).
- **A deeper line of reads for short pieces**: priced above, not built.
- **The session at 131,072 with the hot set pinned**, on a quiet drive (the pair above is not to be
  trusted), and a last pair against main's executable as built: the arms without are this build
  with `KEYHOLE_BACK=0`, whose path for the leavers is main's.
- No control was run.

# The sixth pass: the CPU's idle for its cache, the encoding, and two prices

A study of 2026-11-28, after the fifth pass's leavers. The questions, from that pass's budget of a
written token (encoding 4.26 ms, idle until the picks 7.46, RAM's experts 6.76 at 44.5 us an
expert): whether the CPU's wait for a layer's picks can bring that layer's experts into its cache;
whether the encoding can be cut; and, priced only, how far the GPU's part is from its floor and
what a short read would gain by standing in for what it lacks. Outputs in `results/cache/tokens/`
(q* and b1). Every number is one run. No engine change is kept: the switches of the study are in
commit 5ab5e7e and out again after it.

**In short:**
- **Named ahead: 41% of a layer's CPU experts with 3 a layer.** On the code reply's written
  tokens, the next layer's router on the layer before's h′ (the batch's own guess) names, with its
  first 1 to 8 outside VRAM and in RAM, 18.2, 31.2, 40.8, 48.3, 54.1, 59.0, 63.0 and 66.1% of the
  2.59 experts a layer that the CPU computes; the token before's CPU experts at the layer name
  12.8%.
- **In the cache an expert takes 25 us for 45 from RAM**; inside a call, an expert read first by
  two other threads saves 10 to 27 us, about 16.5 at 2 to 4 a call.
- **So 3 a layer were worth 0.84 ms a token by product (3.7%), and gave 1.1 to 1.7% measured**,
  posted at the wait for the picks; posted where the CPU's part of the layer before ends, -0.8
  and +3.8% in two jobs. The CPU's experts lose 0.5 to 1.4 ms a token, and the main thread's
  encoding gains 0.7 to 1.2 of it back. Not kept.
- **The encoding is not on a token's path**: in every run the picks of 0.0 to 0.1 of 48 layers were
  there when the CPU looked for them, so the encoding ends inside the GPU's part of the layer
  before; cutting it only lengthens the wait. Not built.
- **The GPU's layers up to their picks read 3.94 GB in 9.96 ms, 396 GB/s**: 70% of the 566 GB/s
  the card gives a plain read; 3.0 ms above that floor, which the second pass found spread over
  every kind of kernel (none more than 0.5 ms) and the dispatches (0.7 ms).
- **A short read that stood in for what RAM lacks**: at most about 44% faster (a piece of 330
  waited 2.12 s of its 4.8 for the drive), at a stand-in share of the order of the SSD's 4.8% of
  a prompt's picks, and every later token reads what it then computed. Priced, not built.

## Naming a layer's CPU experts before its picks (a)

`KEYHOLE_GUESS=1 KEYHOLE_TIMES=1` (commit 5ab5e7e): a step also runs each layer's next router on
its h′ after its VRAM experts, into mapped RAM, and the CPU counts, at the next layer's picks, how
many of the experts it computes the guess's first n (outside VRAM and in RAM) or the token
before's CPU experts at that layer would have named. The code reply, 200 tokens after the code
prompt, ctx 32,768 (`q1.txt`; the record's prompt tokens, the second pass, gave 40.0 to 44.1% for 3
and 48.0 to 51.4% for 4):

| first n named | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | the token before's (2.56 a layer) |
|---|---|---|---|---|---|---|---|---|---|
| share of the CPU's 2.59 experts a layer | 18.2% | 31.2% | 40.8% | 48.3% | 54.1% | 59.0% | 63.0% | 66.1% | 12.8% |

## An expert in the cache (b)

`kbench cached $MFLASH 8 200` and `... mixed` (`b1-cached.txt`; the engine's own call on 2,879 of the
model's experts in RAM, the caller spinning 200 us before each call as it does while the GPU computes):

| an expert, us (the fit over calls of 1 to 6) | |
|---|---|
| from RAM | 44.9 (19.5 a call) |
| the same group again | 25.3 |
| read first by 1, 2, 4 other threads | 26.6, 25.9, 25.6 |
| in a call of n, a hit read first by 2 threads saves, n = 2 to 5 | 10.5 to 26.6, about 16.5 |
| the pull itself by 2 threads: 1, 2, 3 experts | 53 to 62, 109 to 116, 158 to 172 us |

The product, before any cost: 40.8% of the some 125 experts a token that the CPU computes, at
16.5 us each, is 0.84 ms of a 22.8 ms token (3.7%); 48.3% with 4 a layer is 1.0 ms, but a pull of
4 takes longer than the 155 us a layer the CPU waits.

## Built and measured: the pull (KEYHOLE_PULL=N)

The pool's three lookers, which spin for 1 ms after a call, read the first N experts of the guess
(their three matrices, a byte of every 64) while they look; the next call ends what they have not
read (`cpu::pull`, commit 5ab5e7e). The same 200 tokens in every arm of every job (`q2` to `q4`,
the arms in turn; ms a token on the CPU's clock):

| posted | arm | written, tok/s | a token | RAM's experts (us an expert) | encoding | waiting for reads |
|---|---|---|---|---|---|---|
| where the CPU's part of the layer before ends | off; 3; off (`q2`) | 38.86; 39.68; 41.14 | | 8.20 (50.9); 6.56 (43.6); 7.64 (48.1) | 5.04; 5.88; 4.70 | 1.23; 1.78; 1.04 |
| the same | 3; off; 2 (`q3`) | 41.94; 40.41; 41.44 | 23.34; 24.26; 23.63 | 6.36 (41.0); 7.60 (45.1); 6.93 (41.4) | 5.81; 4.66; 5.86 | 1.43; 1.38; 1.29 |
| at the wait for the picks | off; 3; 2 (`q4`) | 41.17; 41.87; 41.62 | 23.80; 23.36; 23.54 | 6.83 (45.6); 6.32 (43.8); 6.56 (43.7) | 4.31; 5.02; 4.96 | 1.77; 1.46; 1.38 |

- **What the pull takes off is the CPU's experts, 0.5 to 1.4 ms a token**: the fit's cost an
  expert falls to 41 to 44 us, and a call's to 20 to 29 us.
- **What it costs is the main thread's encoding, 0.7 to 1.2 ms a token**, whether the lookers read
  while it encodes or while it waits: the 8 MB a layer they read take the room of what the
  encoding finds in the cache. The encoding is off a token's path (below), but the time it gains
  comes out of the wait for the picks, which is then too short for the pull to finish.
- Over the three jobs the pull of 3 is 1.9% faster than the runs without by tok/s (41.16 for
  40.40; job by job -0.8, +3.8 and +1.7%), against 3.7% by product; the runs without differ among
  themselves by 6% (38.86 to 41.17). Not kept.

## The encoding (2)

The CPU encodes and submits layer l + 1 between the end of its part of layer l - 1 and its wait
for layer l's picks; the GPU computes layer l meanwhile. In every run of these passes the picks of
0.0 to 0.1 of 48 layers were there when the CPU began to wait for them (the CPU's clock line), so
the encoding always ends inside the GPU's layer: 4.26 ms of it make no token longer, and less of it
would only lengthen the wait. What it is made of, by the first pass and qwen4.rs: some 1,066
dispatches a token, 22 a layer, in three passes, with 4 to 5 copies, the hand-off's events and one
submission a layer; 2.6 to 3.0 ms in kbench, 4.3 to 5.0 in the engine today. Fewer dispatches change the
GPU's work, and recording a layer's commands once is what wgpu does not offer for compute. Not built.

## Priced: the GPU's part against its floor (3a)

By the second pass's list of bytes and this pass's clock: the layers up to their picks read 3.94
GB a token (7.29 ms at the 540 GB/s a product of ours gets), in 9.96 ms, 396 GB/s: 70% of the 566
GB/s that the card gives a plain read, 3.0 ms above that rate. The second pass split what is above
its 540: no kind of kernel holds more than 0.5 ms, the dispatches themselves some 0.7 (650 at 1.1
us), and it judged 0.3 to 0.6 ms to be what another pass over the kernels would find. The shared and
VRAM experts read some 1.22 GB (351 picks of 2.76 MB, and the shared experts' 251 MB) in 3.05 ms
(400 GB/s), the output 675 MB in 1.24 (545). The whole GPU part of a token, 5.8 GB in 14.25 ms,
runs at 72% of the card's read rate.

## Priced: a short read that stands in (3b)

The piece of 330 positions of the fifth pass took 4.8 s, of which the main thread waited 2.12 s for
the drive. Routed as a written token is (a mask of what VRAM and RAM hold, a stand-in for the
rest), it would wait only for what it picks among experts on their way, which RAM counts as held
from their read's start: at most the 2.12 s less, 44% faster, and less by what of that wait was
for reads ahead. What it would stand in for is of the order of the picks whose read had not begun
when a piece wanted them, 4.8% of the code prompt's picks; and a prompt's stand-ins are in the
keys, values and recurrent state that every later token reads, where a written token's are in its
own position only. Not built: it changes the bits, and its cost to the output was not measured.

## Not done, not checked (the sixth pass)

- **The pull in a session**, where the CPU computes more experts a token: the code reply only.
- **A pull by other threads than the lookers**, or of fewer bytes than the whole expert.
- **The encoding's own split** by part: not timed, as it is off the path.
- No control was run.

# The seventh pass: reading a prompt

A study of 2026-11-29. The question: whether Qwen3.8-Flash-Next's batch kernels, which were never
looked at for it, read every position's input again from beyond the card's L2 for every tile of
rows, as Ornith-1.5's K-quant kernels did before their second pass (`results/kernels-kq.md`, "The
second pass"), and whether a prompt reads faster once they do not. The run of record is the code
prompt of 1,354 tokens with `--tokens 100 --ctx 32768 --no-wait 0 --batch 1024 --ram-gb 24`, read in
a piece of 1,024 and one of 330. Outputs are in `results/cache/flashread/` (not shipped). No control
was run.

```
K=engine/target/release/kbench.exe
KEYHOLE_TIMES=1 $E run $MFLASH $WARMQ $C/qwen-engine/code.bin --tokens 100 --ctx 32768 --no-wait 0 --batch 1024 --ram-gb 24   # the run of record; KEYHOLE_SSD_LOG=FILE for the drive's log
$E timing $MFLASH $WARMQ --ctx 32768 --batch 1024 --ram-gb 24     # the GPU's part of a run of 1,024 alone, by kind
$K qlong 1024 5                                                    # a piece's dense products by candidate, each checked for a step's bits
```

**In short:**
- **A piece of 1,024 was mostly the CPU's lap, and that lap mostly the drive.** On main, ms a
  layer: until the picks are read 61.0 (the GPU's clock up to the picks 56.0), the moves and the
  shared expert 17.8, the scratch 7.6, the CPU's experts 117.5. The GPU's experts by expert took
  21.6 ms beside that lap, so the lap is not a wait for them; split (this pass's `KEYHOLE_TIMES`
  line, the same code), 124.3 ms of it were 71.9 waiting for the drive, 50.8 computing and adding,
  1.6 `settle`. The dense products were 1.48 of the GPU's 2.07 ms a position (`timing`), some 29 ms
  of the 56 a layer up to the picks.
- **They walked beyond the cache.** In the grid's order the attention's q, k, v (13,312 rows of
  2,560) ran at 2.17 T multiply-adds a second, 4.71 in blocks the L2 holds; and every product halved
  its 64 thread-sums with 32 to 1 threads while the rest waited, which made the products of narrow
  rows (320 and 640 weights) the slowest of all at 0.7 to 1.0 T. Both are mended with the same bits
  (`qwen4_kernels::batch`, below): a piece's products 1,685 → 1,089 ms, `timing` 2.07 → 1.53 ms a
  position, a piece's layer on the GPU's clock up to the picks 56.0 → 44.1 ms.
- **The prompt does not read faster.** The drive makes 60,828 to 60,849 reads, 56.06 to 56.08 GB,
  in every run of record, and is busy 94% of the run's 17.5 s at 3.39 GB/s; the 12 ms a layer the
  GPU gives back are spent waiting for it. Main, this pass, main in turn in one job: 85.75, **87.02**, 86.20
  tok/s read, 45.32, **45.11**, 44.75 written. Two earlier jobs in the two orders gave 90.88 and
  87.00, 92.96 and 86.90 (the first of a job reads faster, whichever it is: its drive gave 3.58
  GB/s, the second 3.41).
- **A long read at depth** (10,000 tokens of this repository's code and prose, read once): 84.8 s,
  **117.93 tok/s**, where main's executable takes 85.6 s, 116.76 (each first in a job of its own).
  The GPU's part is 9 to 13 ms a layer shorter in every piece and the drive takes it back there too.
- **The card after it idled**: a layer's products, run after the same work, took 33.5 ms; run after
  100 ms of an idle card, 47.0 (kbench). A piece's layer starts after its CPU's lap, which is where
  most of the 22 ms between the piece's clock (56.0) and `timing` (33.9) go.
- **Tried and not kept**: the halving by one thread in its registers (not the bits); the experts
  by expert in blocks and spread (22.3 → 17.1 ms a layer, the same sums, but beside a CPU lap five
  times as long).

## A piece's budget

`KEYHOLE_TIMES=1`, the run of record, ms a layer (`m1.txt`, main at c3724ae; `r1.txt`, the last
pair: main at 9d6b2c6 and this pass in turn):

| | main (`m1`) | main (`r1`) | this pass (`r1`) |
|---|---|---|---|
| piece of 1,024: until the picks are read (on the GPU's clock up to the picks) | 61.0 (56.0) | 61.1 (56.0) | **49.1 (44.1)** |
| the moves and the shared expert | 17.8 | 20.2 | 23.7 |
| the scratch: reads, packing, the copy and tables | 3.9, 3.3, 0.4 | 5.2, 3.0, 0.4 | 5.6, 3.1, 0.4 |
| the CPU's experts (waiting for the drive, computing and adding, `settle`) | 117.5 | 130.2 | 137.9 (86.1, 50.2, 1.6) |
| a layer, all of it | 204.3 | 220.5 | 220.1 |
| the VRAM experts by expert, on the GPU's clock | 21.6 ms, 3.14 µs a pair | 22.0, 3.20 | 22.5, 3.28 |
| piece of 330: until the picks are read (GPU's clock); the CPU's experts | 23.6 (20.9); 73.1 | 23.7 (21.0); 73.6 | 20.1 (17.3); 73.5 (49.3 the drive) |
| the prompt read, tok/s; written | 90.48; 43.52 | 85.75; 45.32 | 87.02; 45.11 |
| ms a token of the prompt: GPU and hand-offs, SSD, CPU experts | 3.0, 4.9, 3.1 | 3.0, 5.5, 3.0 | 2.5, 5.9, 3.0 |

A layer of the piece takes as long either way: what the GPU gives back reappears in the moves (which
wait for the reads of the experts they move in) and in the CPU's waits. The drive's log of each run
(`python -I ssdprobe/ssdlog.py r1-N.ssd`): 60,849 reads, 56.08 GB, the drive busy 16.57, 16.56 and
16.52 s of the run's 17.6, 17.5 and 17.6, at 3.39 GB/s, 95% of that time with 8 in flight. The
store's note (store.rs `READERS`) has this file at 4.4 to 4.7 GB/s with 8 in flight on 2026-11-27
and 4.8 with 12 to 32: the rate is the drive's state that day, not the depth.

`timing --batch 1024` (`m1.txt`, `a1.txt`), ms a position:

| | main | this pass |
|---|---|---|
| the GPU's part of a run of 1,024 alone | 2.07 | **1.53** |
| Q8_0 products (3.437 GB of weights) | 1.15 | 0.79 |
| IQ4_NL products (0.196 GB) | 0.29 | 0.16 |
| the routers (0.126 GB) | 0.04 | 0.02 |
| the VRAM experts position by position; the delta rule; the attention; norms and gates | 0.35; 0.29; 0.06; 0.05 | 0.35; 0.30; 0.07; 0.05 |

## The dense products

`kbench qlong 1024 5` (`k2.txt`; kbench's own model: random weights in the file's shapes and the
4-bit file's formats, qwen4.rs's layouts): every product a piece of 1,024 positions runs, µs at the
median of 5 rounds in alternation, each the best of 3 runs after the same work; every candidate
checked for the step kernel's bits at every position.

| product (runs a piece) | as built | in blocks of 64x16 | spread | both | `batch` takes |
|---|---|---|---|---|---|
| hc_attn_down Q8_0 324 x 10,240 (48) | 2,119 | 1,156 | 1,233 | 964 | both |
| hc_attn_up Q8_0 10,240 x 320 (48) | 4,750 | 4,725 | 2,956 | 2,474 | both |
| linear q,k,v,z,b,a Q8_0 16,480 x 2,560 (36) | 10,307 | 9,928 | 11,701 | 10,337 | blocks |
| linear out Q8_0 2,560 x 6,144 (36) | 4,767 | 3,658 | 4,617 | 3,739 | blocks |
| attention q,k,v Q8_0 13,312 x 2,560 (12) | 16,052 | 7,404 | 15,207 | 8,222 | blocks |
| attention out Q8_0 2,560 x 6,144 (12) | 4,876 | 3,655 | 4,654 | 3,745 | blocks |
| indexer q,k bf16 640 x 2,560 (12) | 993 | 798 | 599 | 499 | both |
| hc_ffn_down IQ4_NL 324 x 10,240 (48) | 1,849 | 1,123 | 1,207 | 855 | both |
| hc_ffn_up IQ4_NL 10,240 x 320 (48) | 4,813 | 4,808 | 2,929 | 2,533 | both |
| routers bf16 513 x 2,560 (95: 48, and the next layer's on h′) | 919 | 766 | 533 | 431 | both |
| shared gate, up Q8_0 1,280 x 2,560 (48) | 1,078 | 940 | 1,010 | 855 | both |
| shared down Q8_0 2,560 x 640 (48) | 1,713 | 1,708 | 913 | 896 | both |
| n-gram key, value IQ4_NL 12,800 x 2,560 (1) | 8,247 | 7,626 | 8,352 | 7,303 | blocks |
| **a piece's products, ms** | **1,684.7** | 1,405.9 | 1,383.8 | 1,116.3 | **1,088.1** (summed from these) |

- **Blocks** (`qwen4_kernels::blocked`): PRODUCT's workgroups taken in blocks of 64 tiles of rows by
  16 tiles of positions, kquant_kernels.rs's BLOCKED over this kernel's PERIOD classes of rows; each
  workgroup computes what it computed in the grid's order. Of the other blocks tried (32x16, 16x16,
  128x8, 32x32), none was faster than 64x16 by more than 3% on any matrix (32x16 on the linear
  layers' input, by 2.6%).
- **Spread** (`spread`): PRODUCT halved each (row, position)'s 64 thread-sums with 32, 16, ..., 1
  threads, each taking all 64 (row, position) pairs in turn while the rest waited at the barrier;
  spread, thread s takes the halving of pair s, every step of it, with the same barrier between
  steps, each add on two sums read from workgroup memory and written back. A pair's sums are 65
  apart, so that a wave's 32 threads reach theirs in 32 banks. It halves the time of the narrow
  products, whose walk is one or two words a thread, and costs the three largest shapes 2 to 11%.
- `batch(source, rows, cols)` spreads where a matrix has fewer than 2,560 rows or its rows fewer
  than 2,560 weights, and takes blocks always: qwen4.rs `product` makes every batch kernel so
  (Flash-Next's products, its head's, the 35B's routers). The test
  `products_give_each_position_the_same` holds `batch`, `spread`, and blocks cut by the grid's edges
  (3x1, 7x2) to the step kernel at every position, in IQ4_NL, Q8_0, f32 and Q4_0.
- **The halving in one thread's registers** (the first try, `k1.txt`) was faster still on the narrow
  products (hc_attn_up 2,876 µs alone, 2,309 in blocks) but not the bits on any matrix: the adds
  were the halving's, written as 63 lets after one barrier, and the driver's compiler orders such a
  chain as it likes. Spread keeps every add in workgroup memory.

**After an idle card** (`k2.txt`, the last line): a linear-attention layer's ten products in one
pass, ms, the same work in the same submission before it, or after the card idled 100 ms:

| | warm | after 100 ms idle |
|---|---|---|
| as built | 33.50 | 46.99 |
| each in its fastest form | 22.17 | 36.90 |

A piece's layer on the GPU starts after the CPU's lap of the layer before (70 to 140 ms, the GPU
idle for most of it once its experts by expert are done), and its clock up to the picks (56.0 ms on
main) is 22 ms above what `timing`, which runs every layer back to back, gives the same kernels
(33.9 ms: 1.59 ms a position without the VRAM experts and the shared expert). About 14 of the 22
are the idle card's; the rest was not taken apart. Not built: a card kept busy through the CPU's
lap spends power for a part of the piece the drive bounds.

## The run of record

The prompt and the written tokens, tok/s, each run with `KEYHOLE_TIMES=1`, the executables in turn in
one job:

| job | first | second | third |
|---|---|---|---|
| `p1`: main (c3724ae), this pass | 90.88; 44.38 | 87.00; 44.19 | |
| `c1`: this pass, main (c3724ae) | 92.96; 45.47 | 86.90; 45.10 | |
| `r1`: main (9d6b2c6), this pass, main | 85.75; 45.32 | **87.02; 45.11** | 86.20; 44.75 |

In `c1` the drive gave the first run 3.58 GB/s (busy 15.67 s) and the second 3.41 (16.46 s) for the
same 56.08 GB; what decides a run's read is where it stands in its job (each run reads about 90
GB, its load included), not its build. Job by job this pass reads 4.3% slower, 7.0% faster and 1.2%
faster than main, 1.3% faster on average: less than the first and the second run of a job differ.
A written token does not run these kernels.

**A read again**, `engine back $MFLASH $WARMQ $C/qwen-engine/code.bin --ctx 32768 --ram-gb 24 --batch
1024 --tokens 1` (`e1.txt`: the prompt from zero, the context taken back to 1,024 and the rest read,
then the prompt from zero once more with what the reads before left in VRAM and RAM): main 14.40 s,
3.90, **12.50 (108.3 tok/s)**; this pass, second in the job, 14.62, 3.77, **12.29 (110.2)**. The
last read's piece of 1,024 still waits 50.9 ms a layer for the drive (of a CPU lap of 102.6).

## A long read at depth

`KEYHOLE_TIMES=1 $E run $MFLASH $WARMQ long-10000.bin --tokens 1 --ctx 32768 --no-wait 0 --batch 1024
--ram-gb 24` (`l1-b4.txt`, `l1-main2.txt`, one job each). The prompt: `engine/src/tiers.rs`, then
`docs/architecture.md` as of c3724ae, 52,941 characters, cut at line ends into 8 chunks of at most
7,000 characters, each cut into tokens by `engine tokens $MFLASH "$(cat CHUNK)"`, joined: 16,267
tokens, of which the first 10,000 (u32 each). Ten pieces, the last of 784; the indexer chooses
from position 2,050 on.

| | main (9d6b2c6) | this pass |
|---|---|---|
| 10,000 tokens read | 85.6 s, 116.76 tok/s | **84.8 s, 117.93 tok/s** |
| the GPU's clock up to the picks, ms a layer, pieces 1 to 10 | 56.0, 60.1, 63.6, 64.0, 63.8, 63.4, 63.6, 62.6, 61.6, 50.3 | 44.1, 48.1, 50.8, 51.0, 51.1, 51.1, 51.0, 50.4, 50.0, 41.5 |
| the CPU's experts, ms a layer | 124.8, 96.9, 107.4, 110.0, 101.9, 90.2, 108.3, 77.8, 66.8, 71.3 | 133.5, 109.6, 121.4, 121.9, 113.5, 102.8, 115.3, 87.9, 75.3, 76.0 |
| of it waiting for the drive | | 83.1, 57.9, 68.2, 64.8, 58.6, 50.2, 59.5, 39.0, 30.0, 31.8 |
| ms a token: GPU and hand-offs, SSD, CPU experts | 3.2, 2.6, 2.7 | 2.6, 3.1, 2.7 |
| experts moved into VRAM; the picks VRAM, RAM, SSD held | 11,394; 63.5%, 33.4%, 3.1% | 11,396; the same |

Deeper in the context the GPU's part grows (the attention, the indexer) and the drive's waits
shrink as VRAM and RAM come to hold the text's experts, but in no piece do the waits fall below
what the GPU gives back: the pieces take as long either way.

## Tried and not kept

| tried | what it gave |
|---|---|
| each output's halving by one thread, in registers after one barrier | not the bits on any of 13 matrices (`k1.txt`) |
| spread on the largest products (16,480 and 13,312 rows of 2,560, 2,560 of 6,144) | 2 to 11% slower than blocks alone |
| `experts_many` and `experts_many_q8` in blocks of 64x16 and spread | the code prompt's piece of 1,024: 17.1 ms a layer for 22.3 on the GPU's clock, 2.49 µs a pair for 3.25 (`f1.txt`), the same sums (the products' test); beside a CPU lap of 124 to 132 ms the prompt cannot read faster by it |

## The gates

On this pass's tree merged with main (9d6b2c6), one rig job a group (`g1.txt` to `g4.txt`):
`cargo test` 148 passed; `verify $MFLASH $C/qwen-engine/warm-wiki-300.bin $C/model-check-qwen.bin
--vram-gb 9 --still` `f6619eb5c28cdb77` a token at a time and with `--batch 46` (3,255 experts in VRAM,
all 2,208 picks, KL 1.3e-9); with `--batch 46 --trades 0` and no `--still` `af0aea7703ac6ea4`; the
budget of 8 (`model-check-qa-k8.bin --top-k 8 --still`) `0887f49479e0968f` a token at a time and with
`--batch 49`, all 2,352 picks; `back` "the same bits at 9 of 9 rows", `2ccb92608d152a86`; the 8-bit
file with `--batch 46` `c275fb8359f772a7` (1,723 experts in VRAM); Ornith-1.5-35B-A3B with
`--batch 54` `94559c10398e2a9d` (4,412 in VRAM, KL -3.6e-10); `lab/start.py short` "all checks passed".

## Not done, not checked (the seventh pass)

- **The drive**, which a read waits for: its rate by depth today (`ssdprobe rawN`) was not probed,
  and nothing here reads less from it. The levers are those of `results/qwen-read.md`'s list (two
  pieces a layer at a time: each expert read once for both).
- **The gates with the head** (`back --vram-gb 5 --head MTP`, `44fb1d4e934ae8fc`), whose fanned
  product runs a batch's kernel: the test holds the Q4_0 kernels to a step's bits, the engine with
  the head was not run.
- **`KEYHOLE_IQ4`'s products into a row** (`into`), made through the same `batch`: not run (no gate
  asks for them); the 8-bit file and the 35B a token at a time and in runs of 8 (their batches only).
- **The idle card**: priced in kbench, not met in the engine.
- No control was run.

# The eighth pass: a piece with the drive at 6 GB/s

A study of 2026-11-29. Since the model's file was written anew in order (`results/qwen-read.md`, "The
file written anew"), the drive reads it at about 6 GB/s where it read it at 3.4 to 3.5, and the run of
record's prompt reads at 134 to 147 tok/s where it read at 85 to 93. The question: whether a piece of
1,024 positions is still bounded by the drive, or whether the GPU's and the CPU's parts, which the
drive hid in the seventh pass, now bound it. One rig job on main as it is (2d479c9, whose engine is
e1917da's: the seventh pass merged, nothing in `engine/` changed since); outputs in
`results/cache/piece/` (not shipped). Nothing in the engine changed, so no gate was run. No control
was run.

```
KEYHOLE_TIMES=1 KEYHOLE_SSD_LOG=m1.ssd $E run $MFLASH $WARMQ engine/fixtures/qwen-code-prompt.bin --tokens 100 --ctx 32768 --no-wait 0 --batch 1024 --ram-gb 24
$E timing $MFLASH $WARMQ --ctx 32768 --batch 1024 --ram-gb 24
python -I ssdprobe/ssdlog.py m1.ssd --at 16.29 22.815 26.161   # the load, the piece of 1,024, the piece of 330, the written tokens
```

(The load ends at the log's longest idle gap; each piece where the log marks the ends of its 1,024
and then its 330 positions together.)

**In short:**
- **A piece of 1,024 is still the drive's.** It reads 35.42 GB (38,436 reads: 12,812 experts, 267 a
  layer) in 6.5 s, and the drive is busy 6.18 s of it, 95%, at 5.73 GB/s, 99% of that time with eight
  reads in flight; it stands idle 0.32 s. Before the rewrite the same piece read 35.69 GB with the
  drive busy 10.10 s of 10.2 at 3.53 GB/s (the fifth pass's log, as `results/qwen-read.md` reads it
  in "The drive under the run of record's prompt"): the floor moved, and the piece moved with it.
- **A layer of it** takes 136.2 ms where it took 220.1: the drive's reads are 129 ms of it, the
  layer's own work without its waits for the drive about 120. So anything that makes the GPU or the
  CPU faster gives such a piece at most the 0.32 s the drive idles, 5%. Its 267 experts a layer are
  about as many as it needs outside VRAM (`route.py`'s 273 a layer for this prompt's first piece,
  `results/qwen-read.md` section 1): reading less means reading each expert for more positions.
- **The piece of 330** (the old way): 14.62 GB in 3.3 s, the drive busy 2.69 s of it (81%) at 5.44
  GB/s, idle 0.56 s in 55 gaps of a millisecond or more, the longest 16 ms: about one a layer, as long
  as the GPU's part of such a layer up to its picks (16.5 ms on its clock), as before the rewrite.
- **The prompt**: 1,354 tokens in 10.1 s, 133.53 tok/s; 100 tokens written at 46.20. The room a
  faster GPU or CPU could use in it is what the drive idles: 0.88 s.
- **The card is still slow after its idle**: the piece's kernels up to the picks take 42.5 ms a layer
  on its clock where `timing`, which runs them back to back, gives about 24 (1.53 ms a position less
  the VRAM experts by position, 0.35, and the shared expert, 0.08, for 1,024 positions, and the next
  layer's router on h′); the piece of 330's take 16.5 for about 8. The hand-offs around them (the
  CPU's sums written, the picks, h′ and the guesses read back, the CPU's look at them) add 5.3 ms a
  layer (47.8 against 42.5). None of it was built: in the piece of 1,024 the drive would take it
  back as waits, and the piece of 330's 0.56 s of idle is the most it could give there.

## A piece's budget, before the rewrite and after

`KEYHOLE_TIMES=1`, the run of record, ms a layer: the seventh pass's build in its last pair (`r1`,
the file as downloaded) and the same code today (`m1-run.txt`):

| | before (the seventh pass, `r1`) | after (`m1`) |
|---|---|---|
| piece of 1,024: until the picks are read (on the GPU's clock up to the picks) | 49.1 (44.1) | **47.8 (42.5)** |
| the moves and the shared expert | 23.7 | 9.9 |
| the scratch: reads, packing, the copy and tables | 5.6, 3.1, 0.4 | 0.9, 3.6, 0.5 |
| the VRAM experts' tables | | 0.4 |
| the CPU's experts (waiting for the drive, computing and adding, `settle`) | 137.9 (86.1, 50.2, 1.6) | **73.1 (15.0, 56.3, 1.8)** |
| a layer, all of it | 220.1 | **136.2** |
| the VRAM experts by expert, on the GPU's clock | 22.5 ms, 3.28 µs a pair | 18.0, 2.60 µs a pair of 6,920 |
| piece of 330: until the picks are read (GPU's clock); the CPU's experts (the drive) | 20.1 (17.3); 73.5 (49.3) | 19.0 (16.5); 48.0 (22.2) |
| the prompt read, tok/s; written | 87.02; 45.11 | **133.53; 46.20** |
| ms a token of the prompt: GPU and hand-offs, SSD, CPU experts | 2.5, 5.9, 3.0 | 2.4, 1.7, 3.3 |

The moves fell with the drive: they wait for the reads of the experts they move in. The whole run's
reads are what they were (60,531 and 55.79 GB for 60,849 and 56.08), the drive busy 10.18 s of the
run's 12.0 at 5.48 GB/s where it was busy 16.56 of 17.5 at 3.39.

The drive's log by part (`m1-ssdlog.txt`):

| part | GB read | the drive busy | its rate then; 8 in flight | idle | the main thread waited |
|---|---|---|---|---|---|
| the load | 33.85 | 5.67 of 6.7 s | 5.97 GB/s; 88% of that time | 1.06 s | |
| the piece of 1,024 | 35.42 | **6.18 of 6.5 s** | 5.73; 99% | 0.32 s, in 18 gaps, the longest 46 ms | 0.75 s in 100 waits |
| the piece of 330 | 14.62 | 2.69 of 3.3 s | 5.44; 97% | 0.56 s, in 55 gaps, the longest 16 ms | 1.01 s in 192 waits |
| 100 tokens written | 5.74 | 1.31 of 2.2 s | 4.38; 42% | 0.85 s | 0.04 s |

What would move the floor is fewer bytes: the levers of `results/qwen-read.md`'s ranked list that
read each expert once for more positions (two pieces of 1,024 a layer at a time; batches of 2,048,
a flag, which read 25% fewer experts and take 247 from VRAM).

## Not done, not checked (the eighth pass)

- **Not built, by this measure**: the card kept busy through the CPU's lap, the read-back's 5.3 ms,
  and the experts by expert in blocks (the seventh pass's 22.3 → 17.1 ms a layer, run beside the
  CPU's lap).
- **One run**, on the file some hours after its rewrite: what the drive gives it a day or more on is
  not known (`results/qwen-read.md`, "The file written anew": 145 to 147 tok/s minutes after the
  copy, 137 two hours on, 134 here). A faster drive would leave the layer's own work, about 120 ms,
  as the bound.
- The long read at depth was not run.
- No control was run.

# The ninth pass: Qwen4-35B-A3B's shapes

A study of 2026-12-04, on Qwen4-35B-A3B with its experts in IQ4_NL ([qwen4-35b.md](qwen4-35b.md),
"The experts in 4 bits"): its GPU is the limit now, and most of a token is the layers up to their
picks and the experts VRAM holds. The question: where those go at this model's shapes (width 2,048,
the mixers' rank 256, 256 experts of 512, 8 a token, 40 layers of which 10 attention), which kernels
run above their floor, and what pays. Three changes are kept, each giving every output its bits; one
more was built and dropped. No control was run.

**In short:**
- **The VRAM experts' gate and up read 195 GB/s**: a thread waited for each word before asking for
  the next. Asking for a thread's whole walk at once (eight steps at this width), each step's add
  written as the one fused multiply-add the driver made of it, takes a pass's experts from 2.46 to
  2.03 ms (one position), 3.85 to 2.86 (two), 4.92 to 3.68 (three), 5.78 to 4.42 (four) on the
  engine. The add had to be written out: asked for eight steps ahead and left to the compiler, 14,322
  of 49,152 words came out otherwise.
- **A run of 2's products ask ahead**, as a step's do: its layers up to their picks 8.05 to 7.63 ms
  after the session-like prompt.
- **Runs of 5 and 6 take the kernel of runs of 2**, three workgroups a row, where the kernel of 8
  positions computed 8 for them: a pass of 5 positions 25.2 to 24.1 ms with seven drafts.
- **The engine, main against this branch** (the same tokens both ways): 600 tokens after the code
  prompt 120.59 to 128.67 tok/s, after the session-like prompt 102.50 to 107.57, with seven drafts
  114.64 to 119.51.
- **What is left** is spread thin: of the layers' 6.97 ms up to the picks in kbench, about 3.8 are
  their bytes' floor, and no kind holds more than 0.4 ms of the rest.

## How it was measured

`kbench` builds the step commands' model in this model's shapes with `KBENCH_MODEL=35b` (random
weights in its layouts: Q8_0 everywhere but the experts, IQ4_NL experts, 7 of a token's 8 picks in
VRAM), and its short runs now take the engine's kernels for runs of 2 and 4 (`kbench` gave them the
kernel of 8 positions before). Its clock reads the layers up to their picks at 6.97 to 7.1 ms a step
where the engine reads 6.3 to 6.5: the same kernels on random numbers, not explained here. Outputs in
the scratch folder of the study (not shipped).

```
K=engine/target/release/kbench.exe
KBENCH_MODEL=35b $K step 10300 1 10      # every kernel timestamped
KBENCH_MODEL=35b $K kinds 10300          # each kind alone, and what leaving it out of the step takes off
KBENCH_MODEL=35b [SWITCH] $K engine 10300 N 10     # a run of N as qwen4.rs submits it; the switches name what was compared
```

## The profile of a step

`kinds 10300` (position 10,300, one position, ms a token), each kind's cost as what leaving it out of
the step takes off; the floor is the bytes at 540 GB/s:

| kernel (runs a token) | MB | floor | in the step | above |
|---|---|---|---|---|
| linear: q, k, v, z, b, a Q8_0 12352x2048 (30) | 806 | 1.49 | 1.47 | 0 |
| linear: out Q8_0 2048x4096 (30) | 267 | 0.50 | 0.51 | 0.02 |
| the delta rule (30) | 126 | 0.23 | 0.59 | 0.36 |
| the four hc products, 260x8192 and 8192x256 (160) | 359 | 0.67 | 0.86 | 0.19 |
| router bf16 257x2048 (40) | 42 | 0.08 | 0.28 | 0.20 |
| the router's picks (40) | 0 | 0 | 0.35 | 0.35 |
| write-backs and norms, lowrank, combine, convolution (310) | 22 | 0.04 | 0.55 | 0.51 |
| attention: q, k, v and out (20) | 290 | 0.54 | 0.57 | 0.03 |
| attention: scores and attend (20) | 84 | 0.16 | 0.52 | 0.36 |
| the indexer (50) | 39 | 0.07 | 0.37 | 0.30 |
| **up to the picks**, the kinds' sum; as qwen4.rs submits it | | 3.8 | 6.10; 6.97 | |
| the shared expert (120) | 134 | 0.25 | 0.36 | 0.11 |
| **VRAM experts: gate, up IQ4_NL** (40, 7 experts) | 330 | 0.61 | **1.69** | **1.08** |
| VRAM experts: down (40) | 165 | 0.31 | 0.40 | 0.10 |
| output: logits Q8_0 248320x2048 (1) | 540 | 1.00 | 0.97 | 0 |

All 910 kernels in one pass with no hand-off take 10.5 ms, what the engine's way takes without its
idle (6.97 + 2.63 + 1.01): the passes and the hand-off cost nothing that shows here. The kinds' sum is
less than the whole by the tails that overlap. A layer reads about 50 MB of fixed weights, 93 us at
540 GB/s; it takes 150 to 175 us.

## Built: the gate and up asking for a thread's whole walk

`experts_in` (qwen4_kernels/experts.rs `gate_up`): the same workgroups, rows and threads, the same
words to each thread and the same halving; each thread asks for its eight steps' words before it uses
the first. Asked for 2 or 4 steps at a time, the kernel was slower than as it was. Asked for all
eight with the add left as `acc += d * (...)`, 14,322 of 49,152 words of act differed: the driver
fuses that add with the scale's multiply in the loop as it was, and did not alike in the longer
straight code. Of six forms written out (`KBENCH_STEPS=1 kbench rewrites experts`), only
`fma(d, dot(lo, x) + dot(hi, x'), acc)` gives the kernel's bits, at 1 and at 8 steps ahead; written so,
every walk gives them (IQ4_NL at 2560x640 and 2048x512, the Flash-Next head's Q4_0, Q8_0 at 2048x512).

kbench, `engine 10300 N 10`, ms on the GPU's clock (shared and VRAM experts):

| | a step | a run of 2 | a run of 4 |
|---|---|---|---|
| as it was (`KBENCH_EXPERTS=plain`) | 2.63 to 2.65 | 3.52 to 3.66 | 4.45 to 4.46 |
| 2 steps ahead | 3.10 | 4.15 | 5.32 |
| 4 steps ahead | 2.88 to 2.93 | 3.63 to 3.67 | 4.95 |
| all 8 | **2.27 to 2.29** | **2.65 to 2.68** | **3.79 to 3.81** |
| all 8, 4 rows a workgroup (`KBENCH_EXPERT_ROWS=4`) | 2.55 | 2.92 | 4.11 |

The 8-bit file's Q8_0 experts (16 steps a thread, `KBENCH_MODEL=35b-q8`): 3.91 as they were, 3.66
with 8 ahead, 3.70 with 16.

## Built: short runs' products

A run of 2's products (one row and two positions a workgroup) ask for four steps of a thread's walk
ahead, as a step's do, each position's add the fused one of the walk as it was (`short_walk`;
`kbench rewrites products`: every word the step's). Runs of 5 and 6 take that kernel with three
workgroups a row. kbench, ms up to the picks + the shared and VRAM experts, single runs or pairs in
alternation:

| run | as it was | the run of 2's kernel asking ahead | the run of 4's kernel |
|---|---|---|---|
| 2 | 8.06 + 2.68, 7.99 + 2.65 | **7.54 + 2.72, 7.53 + 2.72** | |
| 3 (the kernel of 4) | 8.43 + 3.14, 8.51 + 3.18 | 8.28 + 3.28, 8.30 + 3.28 | |
| 4 | 8.96 + 3.74, 8.94 + 3.74 | 8.74 + 3.89, 8.68 + 3.89 | asking ahead: 9.52 + 4.06 |
| 5 (the kernel of 8) | 10.72 + 4.17, 10.76 + 4.18 | **9.61 + 4.34, 9.74 + 4.37** | 10.10 + 4.26 |
| 6 | 11.26 + 4.61, 11.31 + 4.64 | **10.18 + 4.80, 10.12 + 4.79** | 10.64 + 4.69 |
| 7 | 11.59 + 5.02 | 11.57 + 5.33 | 11.29 + 5.16 |
| 8 | 11.96 + 5.45 | 11.77 + 5.73 | 11.66 + 5.54 |

So runs of 2 ask ahead, runs of 5 and 6 take the run of 2's kernel (qwen4/open.rs `prod_on`), and
runs of 3, 4, 7 and 8 keep their kernels: the gains there are 0.1 to 0.2 ms, inside two runs'
spread, or losses. The output matrix keeps the kernel of 8 positions for runs of 5 and 6: with the
run of 2's, a checking run of 5's output took 1.48 ms for 1.28 on the engine.

## The engine, main against the branch

Main (e3a246e) and this branch's build in one sitting (8f0da9b's kernels for the first two prompts, whose passes have 4 positions at most; 4e90ce9 for seven drafts), one run each, the 4-bit word's settings, the
most likely token, 600 tokens; the same tokens and the same drafts both ways:

```
D=models/Qwen4-35B-A3B-GGUF
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 $E run $D/Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002.gguf \
    engine/fixtures/qwen4-35b-warm-wiki-1200.bin PROMPT --tokens 600 --ctx 65536 --ram-gb 16 --batch 1024 --head $D/mtp-Qwen4-35B-A3B-Q4_0.gguf [--draft 7 --sure 0.15]
```

ms a pass by the positions its checking run had, all of it (on the GPU's clock: the layers up to
their picks, the shared and VRAM experts):

| positions | session-like prompt, main | branch | code prompt, main | branch | code, seven drafts, main | branch |
|---|---|---|---|---|---|---|
| 1 | 13.0 (6.47, 2.46) | **12.8** (6.46, 2.03) | 13.6 (6.31, 2.52) | **13.2** (6.31, 2.07) | | |
| 2 | 16.5 (8.05, 3.85) | **15.3** (7.63, 2.86) | 16.3 (7.75, 3.82) | **15.0** (7.32, 2.83) | 17.0 (7.65, 3.49) | **16.0** (7.25, 2.63) |
| 3 | 19.6 (8.85, 4.92) | **18.8** (8.88, 3.68) | 18.8 (8.42, 4.75) | **18.0** (8.44, 3.59) | 19.2 (8.41, 4.71) | **18.5** (8.46, 3.57) |
| 4 | 20.7 (9.38, 5.78) | **19.5** (9.37, 4.42) | 21.4 (9.02, 5.57) | **20.3** (9.05, 4.30) | 21.7 (8.98, 5.37) | **20.8** (8.98, 4.16) |
| 5 | | | | | 25.2 (10.78, 5.85) | **24.1** (10.15, 5.00) |
| 6 | | | | | 29.4 (11.46, 6.08) | **28.5** (10.81, 5.34) |
| 7 | | | | | 28.1 (11.89, 7.31) | 27.1 (11.93, 6.22) |
| tok/s | 102.50 | **107.57** | 120.59 | **128.67** | 114.64 | **119.51** |
| passes; tokens a pass | 374; 1.60 | | 298; 2.01 | | 245; 2.45 | |

(Passes of 6 and 7: 5 and 2 of them.) A pass gains less than its GPU's parts: the GPU now waits for
the CPU's sums longer (session-like prompt, ms a token: 0.50 to 0.62; code 0.54 to 0.64), the 10 to
12% of the picks RAM holds. Per token on the GPU's clock, the code prompt: 6.41 to 5.95 ms.

## Built and dropped: a step's attention in parts

ATTEND has one workgroup a head and position, 16 for a step of this model. A kernel that cuts a
head's 64 columns among four workgroups of 64 threads, each making ATTEND's sums for its columns
(the scores' sum as ATTEND's 256 threads and fold make it, four threads' worth a thread), gave every
word of ATTEND's (`kbench rewrites attention`, 7 runs from 1 to 12 positions, dense and sparse) and
nothing in time: a step's layers 7.09 ms either way, a run of 2 7.62 for 7.56, a run of 4 9.52 for
9.36. Not kept.

## Not done, not checked (the ninth pass)

- The rest of the profile: the delta rule (0.36 ms above its floor), the router's picks (0.35), the
  indexer (0.30), the write-backs and small kernels (0.51), each with its own reason in the earlier
  passes. The router's bf16 product asking for all 8 steps (`KBENCH_AHEAD_BF16=8`): 7.03 ms for 7.09
  a step, 7.78 for 7.62 a run of 2: nothing.
- Runs of 7 and 8 by the run of 4's kernel: 0.16 and 0.21 ms less in kbench, inside the spread; it
  would leave qwen4.rs's kernel of 8 positions unused, so not built.
- The VRAM experts' down kernel (0.10 ms above its floor) was not rewritten.
- One run each on the engine, in one sitting; no repeat. kbench reads a step 0.5 to 0.8 ms above the
  engine, not explained.

**The gates on the final code** (4e90ce9 and its records): `cargo test`, 146 passed; `kbench
rewrites`, the same bits; Flash-Next `verify --still` and with `--batch 2` and `--batch 5`,
`f6619eb5c28cdb77`, all 2,208 picks; its sparse attention `0887f49479e0968f`, 2,352 picks; `back
--vram-gb 5 --head` with its head, the same bits at 9 of 9 rows, `44fb1d4e934ae8fc`; Qwen4-35B-A3B's
8-bit file `c01cb1a95f03ab1d` (a step, `--batch 2`, `--batch 5`), its 4-bit file `7b1ae35bde8da98a` (a
step, `--batch 2`, `--batch 6`), all 1,840 picks, KL about 1e-9; its head's check, cache
`eed15236e4922751` both ways. Not run: `--batch 46`, the experts moving, a batch's trades, the
tokenizer and chat format (untouched).

# The tenth pass: fewer dispatches up to the picks

A study of 2026-12-04 at Qwen4-35B-A3B's shapes, after the ninth pass: of a step's 6.97 ms up to the
picks in kbench, about 3.8 are its bytes' floor and the rest is spread over small kernels and some 640
dependent dispatches. The question: which of those can go, with every output's bits kept. Three changes
are kept; a fourth (the write-backs) was built, moved the bits, and is not kept. No control was run.

**In short:**
- **The mixers' low-rank step, up product and output in one kernel** for a step and a short run
  (`k::mixer_up`): two dispatches fewer in each of a layer's two mixers and the output's, and g_up and a
  never written. kbench, a step's layers up to their picks: 6.62 and 6.65 ms to 6.46 and 6.50.
- **The router's picks** sort as many places as the layer has experts (256 here, 512 before) and work
  out each pick's weight and place in Routed in a thread of its own: 6.71 and 6.46 ms to 6.41 and 6.37.
- **Runs of 7 and 8 take the products' kernel of runs of 4**, two workgroups a row, but for the output
  matrix, which keeps the kernel of 8 positions (with the run of 4's it took 1.44 and 1.56 ms for 1.40 and
  1.47 alone).
- **The engine, main against this branch**, the same tokens both ways: after the session-like prompt
  108.70 to 110.19 tok/s, a pass of one position 12.5 to 12.3 ms, of two 15.1 to 14.9; after the code
  prompt 129.45 to 131.28 tok/s. About 0.2 ms a pass, less than kbench's 0.3.
- **The head's draft step** is a layer's kernels and its output: its waits moved by 0.01 ms or less. Its
  output matrix (75.5 MB in Q4_0 over the 65,569 tokens of its list) runs at 434 GB/s, 0.175 ms.

## How it was measured

kbench as in the ninth pass (`KBENCH_MODEL=35b`), each pair in alternation in one job, 30 runs a
number (10 runs were 0.1 to 0.3 ms apart from one another on the same build). The switches name what
was compared; with none, kbench builds the kernels as qwen4/open.rs has them.

```
K=engine/target/release/kbench.exe
KBENCH_MODEL=35b [KBENCH_FUSE=0|two] [KBENCH_PICK=ac13066] [KBENCH_SHORT_BY=short] $K engine 10300 N 30
$K rewrites mixer; $K rewrites picks          # each rewrite's bits against the kernels it stands for
$K outputs [ROWS] [q4]                       # the output matrix for runs of 1 to 8, by each short run's kernel
```

## The mixers in one kernel

A mixer was four dispatches: the down product into c; LOWRANK, a = silu(c / 4) and w_s; the up product
into g (4 x 2,048 rows of 256 here); COMBINE, h = (1/4) Σ_s n_s σ(g_s). `k::mixer_up` takes the up
product's four rows of an element, one in each stream (PERIOD = D, four rows a workgroup), reads its
input as LOWRANK makes it straight from c, halves each row's sums as the products do, and writes h as
COMBINE does; the workgroup of element 0 writes w_s. A batch's piece (more than 8 positions) keeps the
three kernels (`Job::long`): it reads the up product's weights once for all its positions.

Bits (`kbench rewrites mixer`): every word of h and w_s the three kernels', runs of 1 to 8 positions, at
Qwen4-35B-A3B's shapes and Flash-Next's, in Q8_0, IQ4_NL and the head's Q4_0, with the inject rows and
without. COMBINE's add is written as one `fma` (the driver fused it so: the same words either way). Of
two positions a workgroup the kernel gave the same bits, of four 471 to 10,166 words other than theirs.

kbench, ms up to the picks, pairs in alternation:

| run | three kernels | one, a workgroup a position (kept) | one, two positions a workgroup |
|---|---|---|---|
| 1 | 6.62, 6.65 | 6.46, 6.50 | |
| 2 | 7.07, 7.10 | 6.97, 7.01 | 7.02, 7.15 |
| 4 | 8.57, 8.59 | 8.49, 8.49 | 8.61, 8.61 |

## The router's picks

PICK sorted all 512 places for any model; it now sorts SIZE, the experts rounded up to a power of two (36
rounds for 256, where 45). After the sort, one thread made the list of picks, their weights and Routed,
one after another; now, where the USED best are all held (always, exact), thread j takes pick j, and each
pick's weight and place in Routed is worked out by its own thread from the same sums in the same order
(each thread adds the USED terms of the softmax as the one thread did). Where a mask leaves one of the
best out, the first thread walks the order for the held as before. `kbench rewrites picks`: every word
of picked and Routed the same as at main 40c1df9 and ac13066, at 10 of 512 experts and 8 of 256, exact
and under masks with each stand-in rule. kbench (`KBENCH_PICK=ac13066` against the kernel as it is): a
step 6.71 and 6.46 ms to 6.41 and 6.37, a run of 4 8.53 and 8.51 to 8.39 and 8.39.

## Runs of 7 and 8

The ninth pass priced runs of 7 and 8 on the kernel of runs of 4 at 0.16 and 0.21 ms less. kbench,
up to the picks + the shared and VRAM experts, two pairs:

| run | the kernel of 8 positions | of 4, two workgroups a row |
|---|---|---|
| 7 | 11.61 + 5.03, 11.69 + 5.06 | 11.20 + 5.13, 11.46 + 5.22 |
| 8 | 12.23 + 5.54, 11.95 + 5.45 | 11.67 + 5.54, 11.62 + 5.52 |

So runs of 7 and 8 take the kernel of 4 for every product but the output matrix. The output's matrix
(248,320 x 2,048 in Q8_0) alone, ms by positions a workgroup (`kbench outputs`, best of 7):

| positions | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| 4 | 1.383 | 1.012 | 1.023 | 1.062 |
| 5 | 1.505 | 1.118 | 1.146 | 1.130 |
| 6 | 1.727 | 1.167 | 1.251 | 1.291 |
| 7 | 2.367 | 1.670 | 1.444 | **1.403** |
| 8 | 2.538 | 1.625 | 1.560 | **1.472** |

The kernel of 8 positions stays for the output's runs of 5 to 8. (Alone, the run of 2's kernel reads a
run of 5 and 6 faster, 1.118 and 1.167; on the engine it took a checking run of 5's output 1.48 ms for
1.28, the ninth pass: not tried again.) On the engine the passes of 8 positions (the copy-again prompt,
72 of them) took 28.3 ms on main and 28.1 on this branch, the layers up to their picks 13.13 and 12.95,
the shared and VRAM experts 7.25 and 7.30: the change of kernel for runs of 7 and 8 was not timed on the
engine apart from the rest.

## Built and not kept: the write-backs asked for at once

AFTER_MOE and AFTER_MIXER ask for five of a thread's elements at a time, then the rest one at a time, and
read x and γ again for the norm. Written as one straight walk, every element and its γ asked for at once
and held in registers for the norm, kbench took a step's layers up to their picks from 6.49 and 6.43 ms
to 6.29 and 6.27. x kept its bits, n did not: with γ (or x and γ) asked for before the fold of the sum of
squares, a third of n's words moved; with the norm's loads after the fold, kbench's check on 3 positions
showed every word the same, but Qwen4-35B-A3B's 4-bit gate moved at its ninth token (KEYHOLE_TRACE:
layer 0's h′), and putting main's write-backs back gave its hash again: the sum of squares, added in
another walk, does not always round as before. Only the norm's loads asked for at once kept the bits (on
64 positions of three sizes and the gate), and gained nothing: 6.39 and 6.30 ms for 6.36 and 6.35. Both
kernels are main's.

## The engine, main against the branch

Main (ac13066) and this branch (6eca6c2) in one sitting, one run each, the most likely token, 600
tokens, the same tokens both ways:

```
D=$MAIN/models/Qwen4-35B-A3B-GGUF
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 $E run $D/Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002.gguf \
    engine/fixtures/qwen4-35b-warm-wiki-1200.bin PROMPT --tokens 600 --ctx 65536 --ram-gb 16 --batch 1024 --head $D/mtp-Qwen4-35B-A3B-Q4_0.gguf
```

ms a pass by the positions its checking run had (on the GPU's clock: the layers up to their picks, the
shared and VRAM experts):

| positions | session-like prompt, main | branch | code prompt, main | branch |
|---|---|---|---|---|
| 1 | 12.5 (6.45, 2.01) | **12.3** (6.25, 2.01) | 13.4 (6.27, 2.00) | **13.2** (6.06, 2.00) |
| 2 | 15.1 (7.60, 2.83) | **14.9** (7.40, 2.82) | 15.4 (7.30, 2.79) | **15.2** (7.09, 2.78) |
| 3 | 18.5 (8.80, 3.62) | **18.3** (8.56, 3.61) | 18.4 (8.43, 3.54) | **18.1** (8.20, 3.53) |
| 4 | 19.1 (9.35, 4.39) | **18.9** (9.27, 4.36) | 20.4 (8.96, 4.25) | **20.2** (8.82, 4.23) |
| tok/s | 108.70 | **110.19** | 129.45 | **131.28** |
| passes; tokens a pass | 378; 1.59 | | 285; 2.11 | |

A token on the GPU's clock: 6.72 to 6.61 ms after the session-like prompt, 5.95 to 5.86 after the code
prompt. The prompts read as fast (10,000 tokens at 486.6 and 488.5 tok/s). The copy-again prompt
(`engine/fixtures/qwen4-35b-copy-again.bin`, 7.32 tokens a pass): 266.21 to 267.45 tok/s.

The same runs, the head's waits (ms a pass): for its first draft step 0.51 both ways after the
session-like prompt, 0.42 and 0.41 after the code prompt; for the second 0.27 and 0.38 both ways. Its step
is a layer of the model's kernels (the two mixers and the output mixer, its attention over the whole
context with its indexer, the router and its picks, its experts) and its output matrix: what this pass
took off a layer, three mixers, a pick, is some 10 us of it. Its output matrix alone: 0.175 ms (best of
7, `kbench outputs 65569 q4`), 434 GB/s; at 540 GB/s it would take 0.14.

## Not done, not checked (the tenth pass)

- The write-backs asked for at once, with their sum of squares as it comes out of that walk (0.15 to 0.2
  ms a step in kbench): its picks, KL and most likely tokens against the lab were not measured.
- The shared expert's SwiGLU folded into its down product (0.02 ms a step in kbench's profile), the
  delta rule (0.36 ms above its floor), the attention and the indexer at long contexts: not tried.
- The head's step was not profiled kernel by kernel; its attention and indexer at 10,000 positions are
  the likeliest part of its 0.5 ms beyond the 0.175 of its output matrix.
- One run each on the engine; no repeat. kbench's pairs are 30 runs each, the engine's passes of 5 to 8
  positions few.

**The gates on the final code** (6eca6c2): `cargo test`, 150 passed; `kbench rewrites`, the same bits;
Flash-Next `verify --still` as a step and with `--batch 2`, `5`, `8` and `46`, `f6619eb5c28cdb77`, all
2,208 picks, KL 1.3e-9; its sparse attention `0887f49479e0968f`, 2,352 picks; `back --vram-gb 5 --head`,
the same bits at 9 of 9 rows, `44fb1d4e934ae8fc`; Qwen4-35B-A3B's 8-bit file `c01cb1a95f03ab1d` (a step,
`--batch 5`, `--batch 46`), its 4-bit file `7b1ae35bde8da98a` (a step, `--batch 2`, `--batch 7`,
`--batch 46`), all 1,840 picks; its head's check, cache `eed15236e4922751` both ways, the GPU's ten best
the CPU's at 282 of 282 steps. Not run: the experts moving, a batch's trades, `back` without the head,
the tokenizer and chat format (untouched).

# The eleventh pass: the head's draft step

Qwen4-35B-A3B's 4-bit-experts word with its head (Q4_0, `KEYHOLE_HEAD_LIST=65536`), the session-like
prompt (`results/cache/qwen-keep/chat.bin`, 10,000 tokens), 600 tokens, the most likely token, the
command of "The engine, main against the branch" above with `KEYHOLE_TABLE=1`.

## The profile of a draft step

`KEYHOLE_HEAD_PROFILE=1` puts each kernel of a draft step in a pass of its own with a stamp after it;
`=2` stamps the step as it runs, before and after, and clocks on the CPU its encoding and submission
and the time from the submission to the CPU's seeing it done. Averages over 256 first steps of a pass
and 180 later ones, at positions 10,000 to 10,412, ms on the GPU's clock (two kernels with no
dependence between them may overlap across a stamp: the shared expert's first product read 0.000):

| kernels | first | later | floor at 540 GB/s |
|---|---|---|---|
| the output matrix (75.5 MB) | 0.156 | 0.151 | 0.140 |
| the ten largest, two kernels | 0.043 | 0.042 | 0.001 |
| the attention: scores and attend over 2,048 of the positions | 0.054 | 0.054 | 0.016 |
| the indexer: q and k, prep, pool, scores, select | 0.035 | 0.038 | 0.008 |
| q, k, v and out (15.3 MB) | 0.034 | 0.041 | 0.028 |
| the eight experts (14.2 MB) | 0.048 | 0.047 | 0.026 |
| eh_proj's two halves (4.7 MB) | 0.019 | 0.025 | 0.009 |
| the rest: norms, three mixers, router, picks, shared expert (some 9 MB) | 0.085 | 0.088 | 0.017 |
| all (each kernel apart) | 0.474 | 0.486 | 0.245 |

As it runs (`=2`, one run, 123 first steps after a step, 133 after a checking run, 185 later ones):

| ms | first, after a step | first, after a checking run | later |
|---|---|---|---|
| encoding and submitting, CPU | 0.090 | 0.082 | 0.120 |
| the step on the GPU's clock | 0.456 | 0.426 | 0.457 |
| from the submission to the CPU's seeing it done | 0.596 | 0.625 | 0.477 |

So a step is some 0.44 ms on the GPU against a floor of 0.25, and its output matrix and its ten largest
are 0.20 of it. The first step of a pass is seen done 0.14 to 0.20 ms later than its GPU time after its
submission, a later one 0.02: something runs on the GPU before it (after a checking run the head's
catch-up of the kept positions; after a step its moves), or the queue starts slowly after an idle. Not
found.

## Built: a draft step's commands encoded ahead

Every draft step's commands are the same (one position, the same buffers); what changes is written
into its buffers. `head_top` now encodes the next step's commands while the CPU waits for the running
one, and `head_run` writes the buffers and submits them (`Head::ahead`; `KEYHOLE_HEAD_AHEAD=0`: as
before). The same kernels in the same order: the same bits.

Main (`5571721`) against the branch, one run each in one sitting, the same 600 tokens (378 passes,
1.59 tokens a pass), ms a pass by the positions its checking run had, drafting in brackets:

| positions | main | branch |
|---|---|---|
| 1 (165 passes) | 12.0 (0.81) | 12.1 (0.79) |
| 2 (152) | 14.9 (1.30) | 14.6 (1.22) |
| 3 (40) | 17.9 (1.89) | 17.7 (1.75) |
| 4 (18) | 18.7 (1.81) | 18.5 (1.70) |
| tok/s | 111.61 | 112.63 |

Drafting gains about 0.07 ms a later step and next to nothing on the first: the first step's wait grew
by what its encoding saved (0.50 to 0.54 ms), as the step waits behind what is described above. The
tok/s difference is inside a run's spread (5%).

## Priced, not built: the first draft step behind a checking run's output

Today, from the logits in RAM to the first step's ten: the CPU's work between runs (the picks, taking
back, the moves' planning, some 0.3 ms), the step's encoding (0.085) and its 0.6 ms from submission.
Were the GPU to run, behind the output, the catch-up as if every draft were kept and the first step for
the most likely token, the CPU would find it done after max(0.3, some 0.48): about 0.5 ms saved where
the guess holds, which on this text is every pass of one position and every pass that kept all its
drafts (165 + 147 of 378, 83%), and up to 0.18 ms lost on the others. About 0.38 ms a pass, 2.8%, with
the most likely token; less when drawn. It needs the most likely token found on the GPU as the CPU
finds it, the head's embedding row read by the GPU from host memory (its table is 286 MB in RAM), the
residuals and the n-gram layer's c kept for a pass that keeps fewer, and the head's cache entries
written again where the guess was wrong. Not built in this pass.

## Not done, not checked (the eleventh pass)

- The code prompt and the drawn token were not timed; one run each on the session-like prompt.
- The cause of the first step's 0.14 to 0.20 ms before it is done was not found.
- The ten largest (0.043 ms in two kernels of ten rounds of a tree each) and the attention's two
  kernels at 10,000 positions (0.054 against a floor of 0.016) were not rewritten.

**The gates on the final code**: `cargo test`, 150 passed; Qwen4-35B-A3B's head check, cache
`eed15236e4922751` filled by the chains and in runs of 8, the same draft and ten tokens in order at 94
of 94 chains at each of 3 steps; `back --head` (the 8-bit head), the same bits at 9 of 9 rows,
`ef9e70d34fde17a3`; the 4-bit file's `verify --still` (a step), `7b1ae35bde8da98a`. Not run:
Flash-Next's gates and `back` with Flash-Next's head (its head runs the same code), the batch sizes.

# The twelfth pass: what a pass's first draft step waits for

Qwen4-35B-A3B's 4-bit-experts word with its head, the command of "The eleventh pass" (600 tokens,
`KEYHOLE_TABLE=1`, `KEYHOLE_HALVES=0`, `KEYHOLE_BAR=0`), on the session-like prompt (`chat.bin`) and the
code prompt (`code.bin`).

## Where the first step's late time goes

`KEYHOLE_HEAD_PROFILE=3` is `=2` with an event the GPU sets as the step's commands reach it
(`Gpu::started`), on which the CPU waits after the submission: from the submission to that event is the
time before the GPU begins the step. First steps are split by the pass before them (one with no draft,
or a checking run). One run each, the same binary, `KEYHOLE_BEHIND=0` (as main) and the branch:

| ms from the submission | first, after a step | first, after a checking run | later |
|---|---|---|---|
| to the step's start, as main | 0.143 | 0.209 | 0.012 |
| to the step's start, the branch | 0.163 | 0.157 | 0.016 |
| to the step seen done, as main | 0.605 | 0.640 | 0.476 |
| to the step seen done, the branch | 0.620 | 0.584 | 0.481 |
| the step on the GPU's clock, the branch | 0.452 | 0.419 | 0.460 |

So the late time is before the step begins. Some 0.05 ms of it after a checking run was the head's
catch-up of the kept positions, submitted after the picks and run before the step: moved behind the
output (below), it is gone. The rest, about 0.15 ms, is not work on the queue: after a step, whose moves
the branch no longer copies on wgpu's queue, nothing is submitted between the output and the first step
but the head's write-back of one row and a copy of 32 KB, both behind the output, and the step still
begins 0.16 ms
after its submission, where a later step, submitted some 0.03 ms after the GPU's last work, begins
within 0.016. A submission to a GPU that has been idle for the picks (some 0.2 ms) begins about 0.15 ms
late. Not checked: whether that is the card's clocks or the driver's queue; calibrated timestamps were
not tried.

## Built: a pass's work behind its output (`KEYHOLE_BEHIND`)

- A checking run's head catch-up goes behind the run's output, before the CPU waits for the logits:
  every position after the first as if all drafts stay, the run's residuals saved first (`Head::saved`,
  `head_run`'s `ALL`). `take_back` then copies the saved residual of the last position that stays into
  `Head::last`, in one submission with the n-gram history's. The entries of the positions that stay are
  the same kernels on the same inputs; the others are written again before anything reads them, as a
  draft step's are.
- A pass of one position (no draft) runs its head's write-back behind its output, and leaves its moves
  to the next pass's first draft step, on the copy engine, as a checking run's are (before: packed in
  the output's shadow and copied on wgpu's queue ahead of the next draft step).
- A prompt (`batch`) first makes the moves a pass left, by that pass's own picks; before, a long piece
  left them to the next step, which made them by the piece's picks.
- `KEYHOLE_BEHIND=0`: as before.

Main (`4cd3a37`) against the branch, one run each in one sitting, alternating, the same 600 tokens with
the most likely token (the same written tokens on both prompts), ms a pass by the positions its checking
run had:

| positions | chat, main | chat, branch | code, main | code, branch |
|---|---|---|---|---|
| 1 | 12.1 | 12.0 | 12.6 | 12.5 |
| 2 | 14.8 | 14.6 | 15.2 | 15.1 |
| 3 | 17.8 | 17.7 | 18.1 | 17.7 |
| 4 | 18.6 | 18.5 | 20.9 | 19.7 |
| planning the moves + waiting for the first draft step, ms a pass | 0.10 + 0.55 | 0.13 + 0.45 | 0.16 + 0.47 | 0.17 + 0.40 |
| tok/s | 111.83 | 112.62 | 131.82 | 133.56 |

(The drawn runs of this paragraph had a fault found on 2026-12-06: `run` read the sampler's
`--top-k 20` as the attention's budget too, 20 positions for 2,048; `results/README.md`, "The drawn
runs' budget". Both builds had it; the tok/s are not the model's.)
Drawn (`--temperature 1 --top-p 0.95 --top-k 20 --seed 1`): planning and the first wait 0.08 + 0.54
against 0.15 + 0.41 on chat, 0.12 + 0.50 against 0.14 + 0.41 on code; code wrote the same tokens, 129.79
tok/s against 130.60; chat's drawn text parted after some 30 tokens (the prompt's pieces of 1,024 add
their sums in an order that follows what RAM holds, so two runs' last bits differ; a draw near a
boundary then parts), so its tok/s (107.93 against 140.74) compares two texts and says nothing.
Flash-Next's default mode (results/now.md's command with `--head`, code prompt, 250 tokens): 65.16 tok/s
on main, 65.05 on the branch; planning and the first wait 0.49 + 1.43 against 0.66 + 1.15.

About 0.07 ms a pass, under 1% and inside a run's spread in tok/s.

## Priced, not built

- **The first step's start**: about 0.15 ms of every pass's first step is the GPU beginning late after
  the picks' idle. A first step submitted before that idle, waiting inside its submission for an event
  the CPU sets once it has picked (with the token's row, its position and `Head::last`'s row written
  into host memory and copied in after the event, as a layer takes the CPU's sums), would begin as a
  layer's hand-off does: about 0.15 ms a pass, 1.1% of a pass of 13.5 ms.
- **The first step behind the output** ("The eleventh pass"): with the catch-up already behind the
  output, it needs the most likely token found on the GPU and its embedding row in host memory. It now
  saves the step (0.44 ms) and its late start (0.15) on the passes where the guess holds (83% of them on
  `chat.bin` with the most likely token): about 0.49 ms a pass, 3.6%. Not built in this pass.

## Not done, not checked (the twelfth pass)

- One run each; the first step's start was measured on the chat prompt only.
- The cause of the late start after an idle (clocks or the driver) was not found.
- The first step behind the output and the step waiting on an event were not built.
- The server's sequence of a pass then a prompt was not run with the moves made at the prompt.

**The gates on the final code**: `cargo test`, 150 passed; Qwen4-35B-A3B's 4-bit `verify --still` (a
step), `7b1ae35bde8da98a`; its head check, cache `eed15236e4922751` both ways, the same draft and ten
tokens at 94 of 94 chains at each step; Flash-Next's `back --vram-gb 5 --head`, the same bits at 9 of 9
rows, `44fb1d4e934ae8fc`. Not run: Flash-Next's `verify` gates, the batch sizes, `back` without the head.

# The thirteenth pass: the next pass's first draft step on a guess, behind the output

"The twelfth pass" priced the next lever for prose-like replies at about 0.49 ms a pass: a pass's first
draft step waits for the CPU to read the logits, pick and submit it, then begins some 0.15 ms late after
the GPU's idle. Built here: the GPU finds the most likely token behind the checking run's output, and the
next pass's first draft step runs on that guess while the CPU reads the logits and picks.

## Built: the first draft step on a guess (`KEYHOLE_GUESS`)

- **The guess.** Behind a pass's run (a checking run, or a pass's run of one position), `k::BEST` finds
  the most likely token after each of its positions, of equal logits the last as sampling.rs
  `most_likely` takes it (two rounds, as the head's ten largest: 64 workgroups a position, then one), and
  sets an event. The CPU, which waits for the run's logits anyway, reads them, and stops where a pass
  that writes the most likely token stops: the first draft that is not the most likely token after the
  position before it. The guess is the most likely token there, at the position after it.
- **The step.** It is submitted behind the head's catch-up of the run and waits inside its submission for
  an event the CPU sets, as a layer waits for the CPU's sums. The CPU puts into RAM the step's `Pos`, the
  row of `Head::saved` (the run's residuals) of the position before, and the guessed token's row of the
  head's embedding, decoded as `head_run` decodes it (the table stays in RAM, 286 MB in Q4_0); the GPU
  copies them in (`k::COPY_ROW` for the residual's row) and runs the step's kernels, which set an event of
  their own once the ten are in RAM. The CPU does its part before it reads the logits.
- **The next pass.** Where its token and position are the guess's, `head_run` runs nothing again and
  `head_top` reads the ten behind the guess's event: the same kernels on the same inputs, the same bits.
  Elsewhere the step runs again as before. What the guessed step wrote into the head's cache past the
  text is written again before anything reads it, as a draft that is not kept leaves it.
- **A guess inside what a draw kept.** A draw may keep a draft that the most likely token would not;
  the guess is then at a position the run kept, and its step wrote over the catch-up's entry there,
  which no later run of the head writes again. `take_back` writes it again, as a catch-up of that one
  position writes it. Found with a trace of every draft step's token and confidence (`KEYHOLE_TRACE`,
  a line added for the check and not kept): drawn on `chat.bin`, without it the confidence parted from
  that of `KEYHOLE_GUESS=0` at position 10,356, 28 positions after the first such guess (10,328), and the
  passes' drafts parted from main's with it (79 passes that made one draft for 77); with it, 3 entries
  written again in 600 tokens, every step's confidence is that of `KEYHOLE_GUESS=0` to the bit and the
  drafts are main's.
- **A pass of one position** makes its moves in its output's shadow again when it guesses, as main does,
  their copies on the queue behind the guessed step: left to the next pass's first draft step (the
  twelfth pass), they were packed after it.
- `KEYHOLE_GUESS=0`: as before; it is also off with `KEYHOLE_HEAD_PROFILE`, and where the head's ten do
  not come into RAM (`KEYHOLE_HEAD_TOP`).

## Main against the branch

The 4-bit word's settings, 600 tokens, `chat.bin` and the code prompt, runs one after another in one rig
job, main and the branch alternating (3 s between two runs):

```
D=$MAIN/models/Qwen4-35B-A3B-GGUF
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 $E run \
    $D/Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002.gguf engine/fixtures/qwen4-35b-warm-wiki-1200.bin PROMPT \
    --tokens 600 --ctx 65536 --ram-gb 16 --batch 1024 --head $D/mtp-Qwen4-35B-A3B-Q4_0.gguf \
    [--temperature 1 --top-p 0.95 --top-k 20 --seed 1]
```

Every pair wrote the same tokens. The loads of the sitting held 5,537 to 5,555 experts in VRAM, one more
or fewer from one load to the next, and a hot set of another size moves the head's drafts (on the code
prompt 45 passes of one position at 5,552, 42 at 5,553): the runs compared pass by pass below have the
same count and the same drafts.

**The most likely token, `chat.bin`** (one job: main, the branch, main; 5,553 experts each):

| | main | branch | main |
|---|---|---|---|
| tok/s | 115.59 | **116.02** | 114.25 |
| ms a pass of 1, 2, 3, 4 positions | 12.0, 14.8, 17.9, 18.6 | 12.0, 14.7, 17.8, 18.6 | 12.3, 14.9, 17.9, 18.8 |
| drafting, ms a pass of 1, 2, 3 positions | 0.78, 1.23, 1.75 | 0.42, 0.86, 1.29 | 0.81, 1.25, 1.80 |
| waiting for the first draft step, ms a pass | 0.53 | 0.01 | 0.56 |
| waiting for the moves' packer; the run for the copy engine | 0.04; 0.04 | 0.17; 0.08 | 0.05; 0.04 |
| the GPU idle for the CPU's sums, a pass of 2, 3 positions | 1.25, 1.79 | 1.43, 2.01 | 1.33, 1.64 |
| the guess held | | 360 of 361 | |

The one guess that did not hold is the last pass's, which no pass follows. The build before `take_back`
wrote a guess's entry again (which a run of the most likely token never does) gave, in two more jobs:
main 113.51 and 112.76, the branch 114.75, 115.20 and 115.17 tok/s.

**The most likely token, the code prompt** (one job: the branch, main, the branch, main; 5,553 experts
each):

| | branch | main | branch | main |
|---|---|---|---|---|
| tok/s | **136.69** | 135.02 | **134.62** | 130.83 |
| ms a pass of 1, 2, 3, 4 positions | 12.5, 14.4, 17.1, 19.6 | 12.4, 14.6, 17.3, 20.0 | 12.3, 14.8, 17.1, 20.1 | 12.9, 15.1, 18.0, 19.9 |
| drafting, ms a pass of 1, 2, 3 positions | 0.63, 0.85, 1.23 | 0.86, 1.22, 1.72 | 0.62, 0.85, 1.23 | 0.86, 1.21, 1.72 |
| waiting for the first draft step, ms a pass | 0.01 | 0.48 | 0.01 | 0.47 |
| waiting for the moves' packer; the run for the copy engine | 0.14; 0.09 | 0.02; 0.03 | 0.13; 0.09 | 0.02; 0.03 |
| the guess held | 290 of 291 | | 290 of 291 | |

135.66 tok/s on average against 132.93, 2.1%; but the second run of the branch was below the first of
main's. The build before (two more jobs): the branch 136.09, 131.43 and 134.62, main 134.03, 131.74 and
131.27.

(The drawn runs of the next paragraph had the fault of `results/README.md`, "The drawn runs' budget":
20 positions of the attention's budget for 2,048, in both builds; the tok/s are not the model's.)

**Drawn as the server draws** (`chat.bin`, one job: the branch, main, the branch; the same text and the
same drafts each run): 166.94, **163.18** for main, 164.23 tok/s; ms a pass of 1, 2, 3 and 8 positions
11.4, 14.4, 16.4, 27.3 and 11.6, 14.6, 16.7, 27.8 against main's 11.6, 14.6, 16.8, 28.2. The guess held
169 of 229 times: 46 of 82 after a pass of one position (where the head had no draft to make, the draw
was the most likely token 56% of the time), 123 of 147 after a checking run. On the code prompt (the
build before `take_back` wrote a guess's entry again; the same text and drafts as main's): 123.33 and
123.31 tok/s against 120.72, the guess held 259 of 373 times (103 of 174 and 156 of 199).

**A scripted Claude Code session** (`lab/session.py session`, the command of results/qwen4-35b.md, eight
requests at temperature 0, each a prompt read after a reply's passes): the eight replies the same as
main's, 1,018 tokens written at 152.2 tok/s against 150.8, the session 14.6 s against 14.7.

## Where the 0.49 ms went

The first step's wait is gone (0.47 to 0.56 ms a pass to 0.01) and drafting is 0.23 to 0.51 ms shorter a
pass, but a pass of `chat.bin` is 0.0 to 0.3 ms shorter (on the code prompt main's two runs differ by up
to 0.7 ms a pass themselves): 1 to 2% of the reply's speed for the 3.6% priced.

- **The moves' packing.** A checking run's moves are packed by a thread of their own from the planning
  on, which ran in the first step's shadow (0.5 ms). On a guess that held, the CPU reaches the end of
  drafting while they are packed: its wait for the packer grew from 0.02 to 0.05 ms a pass to 0.13 to
  0.17, the checking run's for the copy engine from 0.03 to 0.04 to 0.08 to 0.09.
- **The checking runs of two and three positions** left the GPU waiting 0.1 to 0.4 ms longer for the
  CPU's sums (above: 1.25 and 1.33 to 1.43 ms; 1.64 and 1.79 to 2.01), and the CPU's own experts in the
  runs of three took 2.96 ms against 2.69 and 2.80. Not explained; the runs' tokens, drafts and moves are
  main's.

## Not done, not checked (the thirteenth pass)

- The moves of a checking run packed by two threads, or on the CPU while the guessed step runs: priced
  at most at the 0.13 ms a pass the packer's wait grew by.
- Why the CPU's part of the checking runs is slower with the guess.
- Flash-Next's speed with the guess (its gates ran; its head takes the same code).

**The gates on the final code**: `cargo test`, 151 passed (`best_is_the_most_likely`: k::BEST against
`most_likely` on four rows of 248,320, ties and negative rows among them); Qwen4-35B-A3B's 4-bit `verify
--still`, all 1,840 picks, KL 1.3e-9, `7b1ae35bde8da98a`; its head check, cache `eed15236e4922751` both
ways, the same draft and ten tokens at 94 of 94 chains at each step; Flash-Next's `verify --vram-gb 9
--still` as a step and with `--batch 4` and `--batch 46`, all 2,208 picks, KL 1.3e-9, `f6619eb5c28cdb77`;
without `--still` `17824bbef4fa73ec`, with `--batch 46 --trades 0` `af0aea7703ac6ea4`; the budget of 8
(`--top-k 8 --still`) all 2,352 picks, `0887f49479e0968f`; `back --vram-gb 5 --head`, the same bits at 9
of 9 rows, `44fb1d4e934ae8fc`. A server's pass followed by a prompt: the scripted session above. Not run:
the batch sizes 2, 3, 5 to 8 and 49, `back` without the head, the tokenizer and chat format (untouched).

# The fourteenth pass: a kernel's machine code, and two rewrites with their bits

Qwen4-35B-A3B's 4-bit-experts word with its head, the command of "The thirteenth pass" (600 tokens,
the most likely token, `chat.bin` and the code prompt). Earlier passes left a rewrite of the
write-backs (0.15 to 0.2 ms a step in kbench) and of the delta rule (its state in registers, a prompt
6% faster) unbuilt because neither gave the kernels' bits, and no written form found them. This pass
reads the machine code the driver makes of a kernel, writes both rewrites as that code computes, and
keeps every bit.

**In short:**
- **`kbench isa KERNEL [CONSTANT=VALUE ...]`** prints a kernel's machine code as the driver compiles
  it for the engine (VK_AMD_shader_info). The driver reorders products and sums and fuses them into
  multiply-adds as it sees fit: DELTA never forms the source's δ = (v − Sᵀk̂) β, and AFTER_MOE adds a
  thread's squares from its second element's.
- **The delta rule of runs of more than one position** (checking runs, a prompt's pieces) holds each
  column of the state in registers (`k::delta_runs`), its row written as the driver computes DELTA's:
  every word of the output and of every copy of the state (`kbench rewrites delta`).
- **The write-backs ask for every element and its γ at once** (`k::after_moe_at`,
  `k::after_mixer_at`), the squares and the norm's products as the driver orders AFTER_MOE's and
  AFTER_MIXER's: every word of x and n (`kbench rewrites writes`).
- **The engine, main against the branch**, the same tokens: `chat.bin` 115.60 and 116.26 tok/s to
  118.96, the code prompt 134.37 to 137.69 and 137.84; the prompts read 16 to 20% faster (`chat.bin`'s 10,000
  tokens at 663 and 665 tok/s to 797, the code prompt's 1,354 at 511 to 584 and 587).

## The profile

kbench (`KBENCH_MODEL=35b kbench kinds 10300`, a step at position 10,300; ms, what leaving the kind
out of the step takes off, and the kind alone), main `1a36efd`, the kinds outside the attention, the
indexer and the experts' kernels:

| kernel (runs a token) | in the step | alone | floor at 540 GB/s |
|---|---|---|---|
| the delta rule (30) | 0.571 | 0.347 | 0.233 |
| router bf16 257x2048 (40) | 0.279 | 0.141 | 0.078 |
| the router's picks (40) | 0.251 | 0.242 | 0 |
| shared: down Q8_0 2048x512 (40) | 0.166 | 0.087 | 0.083 |
| after_mixer: write-back, norm (40) | 0.150 | 0.103 | 0.012 |
| after_moe: write-back, norm (39) | 0.145 | 0.101 | 0.011 |
| linear: convolution (30) | 0.066 | 0.037 | 0.018 |
| shared: swiglu (40) | 0.035 | 0.028 | 0 |

`kbench engine 10300 1 30` (a step as qwen4.rs submits it): up to the picks 6.41, the shared and VRAM
experts 2.14, the output 1.01 ms. On the engine (main `1a36efd`, `chat.bin`, KEYHOLE_TIMES=1), a pass of
one position took 11.8 ms: on the GPU's clock the layers up to their picks 6.24, the shared and VRAM
experts 2.03, idle until the CPU's sums 0.84, the output 1.01; a pass of two 14.8 (7.37, 2.84, 1.43,
1.02), of three 17.6 (8.56, 3.69, 1.70, 1.07). Drafting waited 0.19 ms a pass for the moves' packer and
0.08 for the copy engine.

## How the driver compiles a kernel (`kbench isa`)

`kbench isa NAME [CONSTANT=VALUE ...]` writes the kernel to SPIR-V through naga as wgpu-hal does for the
engine (bounds checks off, workgroup memory zeroed by the driver, the constants applied), makes a compute
pipeline on a device of its own with VK_AMD_shader_info, and prints the driver's disassembly (the
registers and scratch it uses on stderr). What it showed:

- **DELTA** (`kbench isa delta KEYS=16 VALUES=32 EPS=1e-6 SCALE=0.08838834764831845 ROW=12352
  COPIES=1`): Sᵀk̂ is kv = fma(decay S, k̂, kv), row after row, eight rows a round; the second walk's row
  is fma(k̂ (v − kv), β, decay S): δ is never formed, β is taken out of the product and fused with the
  add; Sᵀq̂ is o = fma(S, q̂, o), row after row; the output ((o γ) r) σ(z), not (o r) γ as written. The
  earlier search (24 forms) wrote the row with δ formed, which no form of the row can round alike.
- **AFTER_MOE and AFTER_MIXER** at width 2,048: the walk of five elements runs once, and the squares
  start from the second element's: e₁², then fma(e₀, e₀, ·), then e₂ to e₇ in order; at 2,560 the walk
  runs twice and the squares go in order from the first. The norm is (r x) γ.

## Built: the delta rule of runs in registers (`k::delta_runs`)

`delta_held` (each thread's column of S in 128 registers, read once from the copy the ring gives the
first position, written only where the ring keeps a copy) with the three statements as DELTA's machine
code has them: kv = fma(decay S, k̂, kv); S = fma(k̂ (v − kv), β, decay S); o = fma(S, q̂, o). `kbench
rewrites delta`: every word of the output and of the state the same as DELTA's for runs of 1, 2, 3, 5, 8
and 64 positions, with one copy of the state and with eight from copy 3. The engine runs it for every
run of more than one position (`Per::Runs`), a step keeps DELTA (`Per::Step`): held, a step was no
faster (below). kbench, the layers up to their picks, ms, pairs in alternation:

| run | DELTA | held |
|---|---|---|
| 1 | 6.38, 6.52 | 6.47, 6.55 |
| 2 | 6.93, 6.97 | 6.82, 6.80 |
| 3 | 7.87, 7.90 | 7.67, 7.64 |

A step's delta rule costs 0.571 ms in the step against 0.233 of its bytes. With both walks' reads of
the state cut out (wrong numbers, `KBENCH_DELTA=cut12`) it costs 0.344, and the step's layers up to
their picks took 6.21 and 6.36 for 6.44 and 6.45; with the first walk's alone cut, 6.47 for 6.44. Held
in registers it reads the state once, all rows at once, and still costs 0.60 in the step: it takes 256
registers and spills 80 bytes a thread to scratch (64 with eight copies; `kbench isa delta_runs ...`). Asking for the state at the kernel's start with its walks as they
were (`KBENCH_DELTA=fetch`, the same bits): 6.48 and 6.49 for 6.41 and 6.44. Where a step's 0.23 ms
goes inside the kernel was not found.

## Built: the write-backs asked for at once (`k::after_moe_at`, `k::after_mixer_at`)

A thread's elements (8 at Qwen4-35B-A3B's width, 10 at Flash-Next's) and their γ are asked for at the
start, where the kernels asked for five, then one at a time, then again for the norm after the fold. x
is written as before (fma(fma(σ(g), f, p + c), w, x); fma(y, w, x)), the squares as the driver adds
them (`squares_order`), each n as (x scale) γ. Written so with γ asked for before the fold, the driver
made the norm (x γ) scale, and a third of n's words moved; a select on a condition no workgroup fails did
not stop it (the driver saw through it); a second use of each x scale, in a least of them all that guards
a store no different from the first, did. `kbench rewrites writes`: every word of x and n the same at
widths 2,048 and 2,560, runs of 1, 3 and 8, the first layer and the others. Other widths keep the
kernels as they were. kbench, the layers up to their picks, ms (`KBENCH_WRITE=main`: as before):

| run | as before | asked for at once |
|---|---|---|
| 1 | 6.50, 6.47 | 6.36, 6.34 |
| 2 | 6.94, 6.94 | 6.84, 6.81 |
| 3 | 7.89, 7.90 | 7.47, 7.83 |

The same logits each way (`kbench engine`'s hashes).

## kbench, both together

`KBENCH_MODEL=35b kbench engine 10300 N 30`, main's kernels (`KBENCH_WRITE=main KBENCH_DELTA=plain`)
against the branch's, alternating, the same logits each way; ms up to the picks:

| run | main | branch |
|---|---|---|
| 1 | 6.41, 6.44 | 6.30, 6.35 |
| 2 | 6.96, 6.96 | 6.71, 6.78 |
| 3 | 7.91, 7.92 | 7.59, 7.56 |
| 4 | 8.53, 8.41 | 8.06, 8.12 |

## The engine, main against the branch

Main (`fed3282`) and the branch's build (the engine of `b9a87d8`), the command of "The thirteenth pass" (the
most likely token, 600 tokens), one rig job a prompt, alternating; every pair wrote the same tokens and
loaded 5,531 experts into VRAM. ms a pass by the positions of its checking run, all of it (on the GPU's
clock: the layers up to their picks, the GPU idle until the CPU's sums):

**`chat.bin`** (main, the branch, main):

| positions (passes) | main | branch | main |
|---|---|---|---|
| 1 (133) | 12.2 (6.23, 1.12) | **11.9** (6.11, 1.04) | 12.1 (6.23, 1.04) |
| 2 (155) | 14.9 (7.35, 1.40) | **14.4** (6.91, 1.39) | 14.8 (7.34, 1.34) |
| 3 (43) | 17.9 (8.57, 1.89) | **17.4** (7.96, 1.93) | 17.9 (8.58, 1.90) |
| 4 (24) | 18.5 (9.26, 0.80) | **17.8** (8.45, 0.86) | 18.4 (9.24, 0.74) |
| tok/s | 115.60 | **118.96** | 116.26 |
| the prompt's 10,000 tokens, tok/s | 663.46 | **797.18** | 664.92 |

**The code prompt** (the branch, main, the branch):

| positions (passes) | branch | main | branch |
|---|---|---|---|
| 1 (45) | **12.4** (5.92, 1.53) | 12.6 (6.02, 1.58) | **12.3** (5.92, 1.46) |
| 2 (165) | **14.4** (6.62, 1.81) | 14.7 (7.06, 1.63) | **14.4** (6.62, 1.78) |
| 3 (64) | **16.6** (7.58, 1.85) | 17.1 (8.15, 1.77) | **16.5** (7.57, 1.79) |
| 4 (18) | **19.0** (8.06, 2.76) | 19.7 (8.85, 2.77) | **19.2** (8.03, 3.12) |
| tok/s | **137.69** | 134.37 | **137.84** |
| the prompt's 1,354 tokens, tok/s | **583.74** | 510.83 | **587.22** |

The layers up to their picks lost 0.1 ms a pass of one position, 0.44 of two, 0.57 to 0.61 of three,
0.8 of four; a pass lost less where the GPU now waits longer for the CPU's sums (passes of two on the
code prompt: 1.78 and 1.81 ms against 1.63), whose experts took as long as before (2.03 to 2.08 ms a
pass of two against 2.04). Per written token on the GPU's clock, the layers up to their picks 3.30 to
3.10 ms (code) and 3.80 and 3.81 to 3.61 (`chat.bin`).

## Priced, not built

- **A step's delta rule** (0.571 ms in the step against 0.233): its state's reads are 0.23 ms of it
  (the cuts above), but neither reading the state all at once (in registers) nor first (the fetch)
  took it off. A head's columns cut among more workgroups would bring more of the card to the reads; the
  output's norm then needs all 128 columns of a head across workgroups, a dispatch of its own (some 2
  us a layer). Not tried.
- **The router's picks** (0.251 ms a step, 40 kernels of one workgroup, a bitonic sort of 256 places in
  36 rounds): a pick's place by fewer rounds (the eight best of each thread's few, then merged) would
  keep the picks and weights; not tried. The router's bf16 product (0.279 in the step, 0.141 alone):
  not tried.
- **The shared expert's SwiGLU folded into its down product** (0.035 ms a step in the step) and **the
  convolution folded into the delta rule** (0.066): not built; each saves a dispatch a layer.
- **The moves' packer and the copy engine** (0.17 to 0.18 and 0.08 to 0.09 ms a pass on `chat.bin`):
  not built.
- **The GPU's wait for the CPU's sums in checking runs of two and three positions** (the thirteenth
  pass): 1.34 to 1.40 and 1.89 to 1.93 ms a pass here on both builds; not looked into further.

## Not done, not checked (the fourteenth pass)

- The scripted Claude Code session and drawn tokens were not run; Flash-Next's speed was not timed
  (its gates ran, and its width takes the new write-backs).
- The machine code was read for this driver (AMD 26.11.2, LLPC) only; another driver may compile the
  kernels as they were otherwise, and the gates would show it.
- `kbench isa` writes the SPIR-V as wgpu-hal 24 does for this engine's settings; it was not compared
  word for word with what wgpu hands the driver. The rewrites' bits were checked on the GPU, not
  through it.

**The gates on the final code**: `cargo test`, 152 passed; `kbench rewrites`, the same bits (with
`writes` and `delta` above); Qwen4-35B-A3B's 4-bit `verify --vram-gb 9 --still` as a step and with
`--batch 2`, `--batch 7` and `--batch 46`, all 1,840 picks, `7b1ae35bde8da98a` (5,086 experts in VRAM);
its 8-bit file as a step and with `--batch 46`, all 1,840 picks, `c01cb1a95f03ab1d`; its head's check,
cache `eed15236e4922751` filled by the chains and in runs of 8; Flash-Next's `verify --vram-gb 9
--still` as a step and with `--batch 46`, all 2,208 picks, `f6619eb5c28cdb77`; the budget of 8
(`--top-k 8 --still`), all 2,352 picks, `0887f49479e0968f`; `back --vram-gb 5 --head` (the head's 4-bit
file), the same bits at 9 of 9 rows, `44fb1d4e934ae8fc`. Not run: the experts moving, a batch's trades,
the batch sizes 3 to 6, 8 and 49, `back` without the head, the tokenizer and chat format (untouched).

# The fifteenth pass: the router's picks, and what was priced after the fourteenth

Qwen4-35B-A3B's 4-bit-experts word with its head, as in the fourteenth pass. The fourteenth pass priced
four things: the router's picks (0.251 ms of a step, a bitonic sort of all 256 places in 36 rounds), the
router's bf16 product (0.279 in the step against a floor of 0.078), a step's delta rule (0.571 against
0.344 with its state's reads cut out), and the moves' packer (0.17 to 0.18 ms a pass waited for). One is
built with every bit kept; the others are measured or priced again below. No control was run.

**In short:**
- **The router's picks find the best USED by ranks and merges** (`k::pick`): each expert's rank in
  its block of 16, the best USED of each block, then the lists merged two at a time (4 rounds for 256
  experts, 5 for 512). All places are put in order only where the held must be found further down
  (never waiting, one of the best not held). The same picks, weights and Routed (`kbench rewrites
  picks`); a step's picks 0.246 and 0.252 ms in the step to 0.181 and 0.191.
- **A step's delta rule with a head's columns among four workgroups** gave nothing even before its
  norm's own dispatch: 0.572 and 0.576 ms in the step for 0.562 and 0.586. Not built.
- **The engine**, the fourteenth pass's build against this one, the same tokens and the same experts in
  VRAM: the layers up to their picks 0.04 to 0.08 ms a pass less; `chat.bin` 116.47 tok/s to 117.31, the
  code prompt 135.14 to 137.03 and 137.11, each pair inside the spread of a run.
- **The scripted Claude Code session** on the final code, once: 1,018 tokens written at 148.2 tok/s, the
  session 14.1 s (reading 7.2, writing 6.9).

## The router's picks (`k::pick`)

The picks need the USED best in order (rule 0 with all of them held, always so in exact mode; the
wanted of rules 1 and 2; the heaviest waited for). Only rule 0 with one of them not held walks further
down the order, for the best of the held. So the kernel now finds the USED best first: each expert's rank
in its block of 16 (an expert comes before another with a higher logit, or the same and a lower number,
as in the sort), the USED best of each block in order, then pairs of lists merged, each kept expert's
place in the merged list its place in its own and the number of the other list's before it, until one
list is left; about 7 barriers where the sort of all places took 36. Where rule 0 finds one of the best
not held, the bitonic sort of all SIZE places runs as before (behind `workgroupUniformLoad`), its first
USED the same. `kbench rewrites picks`: every word of picked and Routed the same as main fdc1dd6's kernel
(kept verbatim as kbench's pick_fdc1dd6.wgsl) and the two before it, 8 of 256 and 10 of 512, exact and
under masks with each stand-in rule, some logits equal.

kbench (`KBENCH_PICK=fdc1dd6`: as before), ms for the 40 picks of a step: timestamped 0.560 and 0.564 to
0.432 and 0.432; alone 0.242 to 0.180; in the step (`kinds`) 0.246 and 0.252 to 0.181 and 0.191. The
layers up to their picks (`engine 10300 N 30`): a step 6.40 and 6.38 to 6.47 and 6.41, a run of 3 7.72
and 7.67 to 7.70 and 7.59: what the picks gain is inside that spread.

## The engine, the fourteenth pass's build against this one

The fourteenth pass's build (the engine of `b9a87d8`, as main `fdc1dd6`) and this one (`b5b8e7c`), the
command of "The thirteenth pass", one rig job a prompt, alternating; each run wrote the same tokens.
The first run of `chat.bin` loaded 5,531 experts into VRAM and the others 5,532: its passes differ (133
of one position for 131), and it is left out of the pass-by-pass comparison. ms a pass by the positions
of its checking run (on the GPU's clock: the layers up to their picks, the GPU idle until the CPU's
sums):

| positions | `chat.bin`, before | after | code, after | before | after |
|---|---|---|---|---|---|
| 1 | 12.2 (6.11, 1.24) | **12.0** (6.05, 1.17) | 12.5 (5.86, 1.59) | 12.6 (5.90, 1.67) | 12.6 (5.87, 1.65) |
| 2 | 14.8 (6.91, 1.72) | **14.7** (6.85, 1.74) | 14.4 (6.54, 1.88) | 14.7 (6.62, 2.06) | 14.4 (6.55, 1.90) |
| 3 | 17.6 (7.95, 2.17) | **17.4** (7.89, 2.04) | 16.7 (7.47, 1.98) | 16.7 (7.54, 1.92) | 16.5 (7.48, 1.87) |
| 4 | 17.8 (8.40, 0.88) | 17.9 (8.33, 1.07) | 19.5 (8.00, 3.23) | 19.6 (8.03, 3.22) | 19.2 (7.96, 3.01) |
| tok/s | 116.47 (115.13 at 5,531) | **117.31** | **137.03** | 135.14 | **137.11** |

The layers up to their picks lost 0.04 to 0.08 ms a pass, as kbench priced the picks. The GPU's wait for
the CPU's sums was longer in this sitting than in the fourteenth pass's (passes of two on `chat.bin`:
1.72 to 1.93 ms against 1.34 to 1.40), the CPU's experts slower (2.08 to 2.35 ms a pass of two against
1.94 to 1.96): the CPU's part, not the GPU's, now sets most of a checking run's time.

## The scripted Claude Code session

`lab/session.py session` (eight requests as Claude Code sends them, temperature 0, replies of 384 tokens
at most; the command of results/qwen4-35b.md, "After the ninth kernel pass"), this pass's build, once:

```
KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_BAR=0 KEYHOLE_SPARE_GB=1.2 python -I lab/session.py session ENGINE OUT \
    $D/Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002.gguf engine/fixtures/qwen4-35b-warm-wiki-1200.bin --ctx 32768 --ram-gb 16 --head $D/mtp-Qwen4-35B-A3B-Q4_0.gguf
```

1,018 tokens written at 148.2 tok/s, the session 14.1 s: reading 7.2 s, writing 6.9. The thirteenth
pass's build took 14.6 s and wrote at 152.2 tok/s, in another sitting; the reading is the faster for
the fourteenth pass's delta rule (7.7 s at `4d5c1ad`), the writing slower with the CPU's experts as above.
Not compared with main in one sitting.

## Measured and priced again

- **A step's delta rule with a head's columns among four workgroups** (`KBENCH_DELTA=split`, 32 threads
  a workgroup, each making the head's q and k norms with the 128-wide tree's adds; its output's norm
  left out, which would need a dispatch of its own): 0.342 ms alone for 0.357, 0.572 and 0.576 in the
  step for 0.562 and 0.586, the layers up to their picks 6.33 and 6.40 for 6.32 and 6.29. Four times the
  workgroups do not read the state faster; with the fourteenth pass's cuts and the held kernel, what a
  step's delta rule waits for is in each thread's own walks. Not built.
- **The router's bf16 product** (0.279 ms in the step, 0.141 alone, its floor 0.078): its 257 rows are
  3.5 us alone, near what any kernel with a halving takes here; most of its cost in the step is the wait
  for the mixer before it. Running the shared expert's gate and up beside it would need no barrier
  between them, and wgpu puts one before any kernel that writes a buffer read since. Not built.
- **The moves' packer** (0.13 to 0.18 ms a pass waited for): its packing already runs on the pool's
  threads (`pack_from`, a matrix a task: three tasks a move); what drafting waits for is the planning
  (0.12 to 0.16 ms on the main thread) and the packing of some three moves after a pass that drafted
  little. Packing the moves after the next run is submitted would change when experts move, and with
  it the hot set and the bits of exact runs that follow. Not built.

## Not done, not checked (the fifteenth pass)

- One job a prompt; the pairs' tok/s are inside a run's spread (the layers up to their picks are not).
- The session was run once, on this build only.
- The never-waiting mode, where the full sort still runs when one of the best is not held, was not
  timed; its picks are checked in `kbench rewrites picks` under masks.

**The gates on the final code**: `cargo test`, 152 passed; `kbench rewrites`, the same bits; Qwen4-35B-A3B's
4-bit `verify --vram-gb 9 --still` as a step and with `--batch 2`, `--batch 7` and `--batch 46`, all 1,840
picks, `7b1ae35bde8da98a`; its 8-bit file as a step and with `--batch 46`, `c01cb1a95f03ab1d`; its head's
check, cache `eed15236e4922751` both ways; Flash-Next's `verify --vram-gb 9 --still` as a step and with
`--batch 46`, all 2,208 picks, `f6619eb5c28cdb77`; the budget of 8, all 2,352 picks, `0887f49479e0968f`;
`back --vram-gb 5 --head`, the same bits at 9 of 9 rows, `44fb1d4e934ae8fc`. Not run: the experts moving,
the never-waiting mode's check, the batch sizes 3 to 6, 8 and 49, `back` without the head.

# The sixteenth pass: what a pass waits for after its picks, and the IQ4_NL levels in workgroup memory

Qwen4-35B-A3B's 4-bit-experts word with its head (the command of "The thirteenth pass" with a context
of 65,536: `chat.bin`, 600 tokens). The question: of a pass's time on the GPU (a pass of one position:
the layers up to their picks 6.1 ms, the shared and VRAM experts 2.0, the wait for the CPU's sums 0.9,
the output 1.0), what can still go with every bit kept. One change is kept; one more was built and
taken out. No control was run.

**In short:**
- **The VRAM experts' kernels take their IQ4_NL levels from a table in workgroup memory**
  (`k::levels_shared`; `KEYHOLE_LEVELS=0`: from a constant array, as before). Indexed by a code it
  reads, the constant array is a load from memory a weight to the driver, and loads from memory come
  back in order: a level waited for every weight asked for before it. The same bits; the shared and
  VRAM experts of a pass 8 to 12% shorter on the GPU's clock.
- **Alone, the passes were no shorter**: after its picks a pass waits for the CPU's experts in most
  layers, and the GPU waited for the CPU's sums for what it saved. Merged with the round's other
  changes, which shorten the CPU's part, a pass of two positions' shared and VRAM experts went from
  2.90 to 2.65 ms and the passes got shorter with them (below).
- **The delta rule's writes of its state** (the step's new state, a checking run's copies for
  `take_back`) are the one large piece of work before the picks that the picks do not need: 0.10 ms of
  a step's layers up to their picks, 0.40 of a run of two positions', 0.55 of three, 0.66 of four
  (kbench). Written while the next position is computed, they cost a little less (0.05 and 0.09 ms a
  pass of two and four on the engine, nothing at three): taken out. Behind the hand-off, where the GPU
  waits, they are priced below.
- **An engine run from a git worktree's own target folder read prompts 3% slower** than the same code
  run from another folder: builds are compared from the same kind of folder.

## How it was measured

kbench at Qwen4-35B-A3B's shapes (`KBENCH_MODEL=35b`), each pair in alternation in one job; the
engine on the command of "The thirteenth pass", one rig job a pair, alternating.

```
K=engine/target/release/kbench.exe
KBENCH_MODEL=35b [KBENCH_NL=const|lds|poly|cut] $K engine 10300 N 20     # the levels' forms (const: the constant array)
KBENCH_MODEL=35b KBENCH_COPIES=4 [KBENCH_DELTA=nowrite] $K engine 10300 N 20   # the delta rule with the engine's four copies of its state, and without its writes
$K rewrites nl                                                            # the table's bits against the constant array
$K isa experts_in COLS=2048 FF=512                                        # also experts_in_plain, experts_in_plain:FORM, delta_runs
```

## Why the constant array was slow (`kbench isa`)

The VRAM experts' gate and up (`experts_in`, 2,048 by 512 in IQ4_NL, eight steps of a thread's walk
asked for at once): the driver made each `NL[code]` a `global_load_b32` from the shader's own memory
(`s_getpc_b64` then a load at an offset): 128 of a thread's 176 vector loads, beside 32 of codes and
scales and 16 of x. Loads from memory are counted together and come back in order (`s_waitcnt
vmcnt`), so a level's load waited for every weight asked for before it, and the waits came between
the weights' loads and the adds. With the table in workgroup memory, written by the first thread
before anything else, the levels are `ds_load_b32` on the other counter (`lgkmcnt`): the kernel asks
for all 27 of its weights' and inputs' loads first (87 VGPRs for 104). The same levels, so the same
bits: `kbench rewrites nl`, every word of act and mix at 2,048 by 512 and 2,560 by 640, in IQ4_NL and
the head's Q4_0.

A level computed from its code instead of looked up (the nearest whole number to a polynomial of
degree 4 in the code, exact for all 16; or the code less 8, wrong numbers, to time it) left the driver
asking for the weights a few at a time (56 to 59 VGPRs, 54 waits), and the kernel was no faster.

kbench, the shared and VRAM experts, ms (`engine 10300 N 20`):

| levels | a step | a run of 2 | a run of 4 |
|---|---|---|---|
| constant array | 2.22, 2.23; 2.28, 2.27 | 2.62, 2.62 | 3.63, 3.71; 3.65, 3.69 |
| table, the first thread writes it (kept) | 2.01, 2.04 | | 3.12, 3.13 |
| table, 16 threads write it | 2.02, 2.04; 2.05, 2.02 | 2.37, 2.38 | 3.02, 3.01; 3.08, 3.01 |
| polynomial | 2.33, 2.37 | 2.98, 2.97 | 4.32, 4.35 |
| the code less 8 (wrong numbers) | 2.24, 2.26 | 2.64, 2.62 | 3.58, 3.54 |

At Flash-Next's shapes the same table took its shared and VRAM experts from 2.97 and 2.93 ms to 2.83
and 2.86 a step, from 3.69 and 3.69 to 3.37 and 3.18 a run of 2. In Flash-Next's step products (its
mixers are IQ4_NL) it changed nothing up to the picks (10.32 and 10.23 ms for 10.33 and 10.48): the
products keep the constant array. The batch's experts by expert are untouched; a piece of fewer than
512 positions computes its VRAM experts with the step's kernels, and so takes the table too.

## The engine

Main (8c85b42) and the branch, the most likely token, 600 tokens, 5,388 experts in VRAM in every run,
the same written tokens in all four; ms a pass by its positions:

| positions | main, two runs | the branch, two runs | shared and VRAM experts, main / branch | idle until the CPU's sums, main / branch |
|---|---|---|---|---|
| 1 | 11.8, 11.8 | 11.9, 12.0 | 2.03 / 1.87 | 1.04, 1.05 / 1.30, 1.47 |
| 2 | 15.2, 15.2 | 15.3, 16.6 | 2.77 / 2.49 | 2.31, 2.30 / 2.71, 3.95 |
| 3 | 16.8, 16.8 | 16.7, 17.1 | 3.66 / 3.23 | 1.63, 1.59 / 1.97, 2.29 |
| 4 | 19.1, 19.0 | 19.1, 18.9 | 4.28 / 3.77 | 2.48, 2.46 / 3.01, 2.92 |
| tok/s | 111.82, 111.72 | 111.31, 107.44 | | |

The layers up to their picks were the same on both builds (6.08, 6.91, 7.90, 8.45 ms). Drawn as the
server draws, on one text, the branch wrote 140.72, 137.25 and 137.93 tok/s against 131.26 and 132.74,
but its runs' CPU experts took 30.4 to 31.0 us an expert and main's 34.9 to 35.3: the CPU's rate moved
from 27.4 to 36.6 us an expert between runs of one build in that sitting, so these runs do not settle
it. On the final build, beside the round's other changes, which take CPU experts off a pass (more of
its picks in VRAM, moves that no longer hold a pass up), the shared and VRAM experts of a pass of two
positions went from 2.90 to 2.65 ms and the passes of one, two and three positions from 11.8, 15.5 and
17.6 ms to 11.3, 14.5 and 16.8 (the round's record of the merged build).

## What before the picks the picks do not need

Every kernel before the hand-off feeds the router or h′ but these: the delta rule's writes of its state
(2 MB a copy a layer), the convolution's window (96 KB a copy a layer), the write-back's x (32 KB),
the n-gram history (one layer). The attention's keys and values are needed (a position attends to
itself), and so are the indexer's raw keys and pooled block (a position scores the block it completes).

kbench, the layers up to their picks with the engine's four copies of the state, ms (`KBENCH_COPIES=4`;
`nowrite`: the delta rule without its writes, wrong state, to time them):

| run | with the writes | without | the writes |
|---|---|---|---|
| 1 | 6.81, 6.69 | 6.68, 6.62 | 0.10 |
| 2 | 7.33, 7.28 | 6.88, 6.93 | 0.40 |
| 3 | 8.42, 8.42 | 7.82, 7.92 | 0.55 |
| 4 | 8.60, 8.61 | 7.97, 7.92 | 0.66 |

They are bandwidth: a run of two, three and four positions writes 120, 180 and 240 MB of copies over
the 30 linear layers, 0.22, 0.33 and 0.44 ms at 540 GB/s. The held kernel (`delta_runs`) also meets a
barrier at each position's first norm, and the driver makes every barrier wait for all the
workgroup's stores first (`kbench isa delta_runs`: `s_waitcnt_vscnt null, 0x0`, then `s_barrier`), so a
copy was written out before the next position began. A form for short runs with every position's
norms before the walk and its outputs' norms after it gave every bit of DELTA's (outputs and copies,
one to eight positions, one and eight copies) and saved little: on the engine the layers up to their
picks 6.85 and 6.87 ms a pass of two for 6.90 and 6.93, 7.89 and 7.91 of three for 7.90 and 7.90,
8.35 and 8.36 of four for 8.45 and 8.45. Taken out.

## Priced, not built

- **The copies behind the hand-off**: a kernel after the VRAM experts that reads the run's first copy,
  redoes the run's k̂ norms, Sᵀk̂ and updates with the same statements (the same bits) and writes the
  copies, where the GPU waits for the CPU's sums (1.0, 2.3, 1.6 and 2.5 ms a pass of one to four
  positions on 8c85b42). At most 0.27 ms a pass by that run's passes, 1.5% of a written token. It must
  stay out of a checking run in halves (the second half reads the copy the first leaves) and out of the
  batch's pieces.
- **A checking run's submissions**: it went in six (its chunks ending at layers 1, 3, 7, 15, 31 and
  40), and two submissions queued in a row leave the GPU 44 us apart (`kbench gaps`): about 0.22 ms of
  a checking run's layers up to their picks. (A checking run's commands are now made ahead, in one
  submission.)

## Not done, not checked

- The table in the head's Q4_0 products (its draft step) and in the K-quant files' IQ4_XS kernels.
- Why an engine run from a worktree's target folder reads prompts slower: the same code read the
  10,000-token prompt at 762 to 775 tok/s from there and 794 to 799 from the scratch folder, the GPU's
  clock the same; its waits for the n-gram layer's rows were longer (182 to 318 ms a pair against 155
  to 195).

**The gates on the final code** (merged with main 8ed25c6): `cargo test`, 168 passed; `kbench rewrites
nl`, the same bits; Qwen4-35B-A3B's 8-bit file `c01cb1a95f03ab1d` (a step, `--batch 4`, `--batch 46`, all
1,840 picks, 2,692 experts in VRAM), its 4-bit-experts file `7b1ae35bde8da98a` (a step, `--batch 46`,
5,086), its head's check, cache `eed15236e4922751` both ways; UD-IQ4_XS `ccedd55e2892fec9` (5,281),
UD-Q4_K_M `60a33d67c58763ac` (3,909); Flash-Next `f6619eb5c28cdb77` (a step, `--batch 46`, all 2,208
picks, 3,255), `back` the same bits at 9 of 9 rows, `2ccb92608d152a86`. Not run: the experts moving, the
budget of 8, the tokenizer and chat format (untouched).

# The seventeenth pass: a prompt's piece kernel by kernel, and its attention by key head

Qwen4-35B-A3B's 4-bit-experts word, a prompt read in pieces of up to 1,024 positions. In kbench a
piece's kernels up to its picks take 18.5, 19.0 and 19.7 us a position a layer for pieces of 100, 300
and 1,024 at position 8,192 (74.1, 227.7 and 806.2 ms for the 40 layers, each kernel timestamped); in
the engine's read of the chat prompt a layer of a piece of 1,024 takes 31.9 to 47.0 ms until its picks
are read, its CPU's experts 11.0 to 20.5. The question: where the GPU's part goes at this model's
shapes, which kernel is furthest from its floor, and how to cut it with every bit kept. One change is
kept. No control was run.

**In short:**
- **The attention is the furthest from its floor.** In a piece of 1,024 at position 8,192 (past the
  indexer's budget: a position attends to some 2,050), the attention took 216.1 ms of the 806.2, 21.6
  ms an attention layer against 1.5 of its multiply-adds. ATTEND takes a workgroup a query head and
  position, and each reads its key head's keys and values for itself, 8 times over for the 8 query
  heads of a key head: 4.2 MB a workgroup, 69 GB a layer from the card's caches.
- **Built: a piece's attention by a workgroup a position and key head** (`k::attend_group`;
  `KEYHOLE_GROUP=0`: ATTEND for every run, as before). Each key and value read serves the query heads
  that read it; each head's scores, maxima, sums and values are added in ATTEND's order, so every word
  of its output is ATTEND's. A step and any run of up to SHORT (8) positions keep ATTEND with their
  scores from ATT_SCORES, as before.
- **kbench**, a piece of 1,024 at 8,192, up to its picks as the engine submits it: 816.93 and 820.18
  ms to 662.37 and 662.29 (−19%); at Flash-Next's shapes (24 query heads over 2 key heads) 1,504.02
  and 1,509.86 to 1,194.43 and 1,198.04 (−21%).
- **The engine**: the 10,000-token chat prompt read at 935.65 tok/s for 822.69 (+13.7%), its first
  8,492 tokens (eight pieces of 1,024, then a piece of 300) at 938.66 for 831.71 (+12.9%); the same
  written text.
- **What is left**, by its gap to its floor (below): the delta rule (149.1 ms of a piece of 1,024, 45
  of it in its norms' sums), the linear layers' input product (156.8 for 67.6 of multiply-adds), the
  mixers' up and down products (108.6 for 30.1).

## How it was measured

kbench builds a piece's commands as the engine has them at this model's shapes. For a piece of more
than SHORT positions that now means the mixers' three kernels (low-rank step, up product, combine);
kbench had run a step's fused mixer for every run, which the engine never does for a piece: the
mixers' rows of a batch in earlier passes are a step's mixer's. Random weights in the file's layouts; the
engine's four copies of the recurrent state.

```
K=engine/target/release/kbench.exe
KBENCH_MODEL=35b KBENCH_COPIES=4 $K step 8192 N 3              # every kernel of a piece of N at 8,192, timestamped (N = 100, 300, 1,024)
KBENCH_MODEL=35b KBENCH_COPIES=4 [KBENCH_GROUP=0] $K engine 8192 1024 3   # the piece as the engine submits it; KBENCH_GROUP=0: ATTEND for every run
[KBENCH_GROUP=0] $K engine 8192 1024 3                          # the same at Flash-Next's shapes
KBENCH_MODEL=35b KBENCH_COPIES=4 KBENCH_DELTA=heldcutn $K engine 8192 1024 3   # the delta rule without its norms' sums (wrong numbers)
$K rewrites group                                               # the attention by key head against ATTEND, word for word
$K isa attend_group                                             # its registers and workgroup memory, 8 query heads a key head
```

The engine: `run` of the 4-bit word's file (`Qwen4-35B-A3B-Q8_0-experts-IQ4_NL`), the head's 4-bit
copy, 16 GB of RAM, a context of 65,536, the most likely token, 8 tokens written, `KEYHOLE_HALVES=0
KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1`, on the chat prompt (`chat.bin`, 10,000 tokens) and on its
first 8,492 tokens; main (97ceee3) and this build in turn in one job, both executables run from the
same folder outside the repository.

## A piece, kernel by kernel

kbench, pieces at position 8,192, ms for the 40 layers, one timestamp after every kernel. The floor:
the multiply-adds at 11.5 T a second (80 compute units, 64 lanes, about 2.25 GHz). The bytes a piece
reads take 6.3 ms of it at 540 GB/s: no kernel is bound by its weights.

| kernel (runs a piece) | a piece of 100 | of 300 | of 1,024 | floor at 1,024 |
|---|---|---|---|---|
| the attention: attend (10) | 16.4 | 59.3 | **216.1** | 15.0 |
| linear: q, k, v, z, b, a, Q8_0 12,352 × 2,048 (30) | 15.0 | 45.2 | 156.8 | 67.6 |
| linear: the delta rule (30) | 13.4 | 40.7 | 149.1 | a chain down the positions |
| the mixers' up products, Q8_0 8,192 × 256 (80) | 6.5 | 18.9 | 63.1 | 14.9 |
| linear: out, Q8_0 2,048 × 4,096 (30) | 6.2 | 18.4 | 62.2 | 22.4 |
| the mixers' down products, Q8_0 260 × 8,192 (80) | 5.4 | 13.9 | 45.5 | 15.2 |
| attention: q, k, v, Q8_0 9,216 × 2,048 (10) | 3.8 | 11.5 | 40.0 | 16.8 |
| attention: out (10) | 2.1 | 6.2 | 20.6 | 7.5 |
| linear: the convolution (30) | 0.8 | 2.3 | 10.2 | |
| the indexer: scores (10) | 0.8 | 2.3 | 8.1 | |
| the rest: write-backs, low-rank steps, combines, router and picks, n-gram rows, the indexer's q, k and choice | 3.8 | 8.9 | 34.5 | |
| up to the picks | 74.1 | 227.7 | 806.2 | |

The attention is 14 times its floor. The delta rule's three norms a position (q̂ and k̂, and the gated
norm of its output: each a sum across the workgroup) are 45 ms of its 149.1 (`KBENCH_DELTA=heldcutn`:
820 to 775 ms up to the picks).

## Built: a piece's attention by key head (`k::attend_group`)

A workgroup takes one position and one key head, with ATTEND's 256 threads: thread `lane` takes the
positions ATTEND's thread of the same lane takes, and does for each of the G query heads of the key
head (8 here, 12 at Flash-Next's shapes) what that thread did for its one: each score as ATT_SCORE's sum
of the 64 four-dim products, each key's four dims read once for the G heads and the queries from
workgroup memory, read there once by the workgroup; the maxima and the sums through FOLD's tree, the G
heads' trees side by side; the numerators and the values a chunk of 256 positions at a time, eight
values loaded and then each head's adds in ATTEND's order; each head's sums over the thread's classes,
then its output and its gate. A thread's scores are held in registers (9 a head at the file's budget),
where ATTEND kept them in workgroup memory, written and read by the same thread. At 8 query heads a key
head: 190 VGPRs, 29,696 bytes of workgroup memory, no scratch (ATTEND: 53 VGPRs, 15,872 bytes).

Bits (`kbench rewrites group`): every word of the output of ATTEND computing its own scores, at 16 and
24 query heads over 2 key heads, keys and values in 32 and in 16 bits (`KEYHOLE_KV16`), runs of 12 at
100 (every position), 64 at 1,990 and 40 at 2,040 (across the budget's edge), 300 at 8,000 and 9 at
9,100 (the indexer's blocks).

kbench, a piece of 1,024 at 8,192, up to its picks as the engine submits it (each pair of numbers two
runs in turn in one job):

| | ATTEND | by key head |
|---|---|---|
| the queries read from memory where they are used (4,608 loads a thread) | 823, 824 | 707, 705 |
| the queries read once into workgroup memory (kept) | 816.93, 820.18 | 662.37, 662.29 |
| the same at Flash-Next's shapes | 1,504.02, 1,509.86 | 1,194.43, 1,198.04 |

## The engine, main against this build

| | main (97ceee3) | this build |
|---|---|---|
| `chat.bin`, 10,000 tokens | 12.2 s, 822.69 tok/s | **10.7 s, 935.65 tok/s** |
| its 9 pieces of 1,024, ms a layer until the picks are read | 40.6 on average (31.9 to 47.0) | 34.1 (30.3 to 44.0) |
| the same pieces' CPU's experts | 14.4 (11.0 to 20.5) | 13.9 (10.9 to 19.0) |
| its first 8,492 tokens | 10.2 s, 831.71 tok/s | **9.0 s, 938.66 tok/s** |
| its 8 pieces of 1,024, until the picks are read | 41.0 (33.5 to 43.7) | 34.3 (30.7 to 38.1) |
| its piece of 300 at 8,192, until the picks are read | 8.4 | 7.3 |
| experts in VRAM | 5,407 and 5,407 | 5,406 and 5,407 |
| the 8 tokens written after: text, tok/s | the same text; 70.96 and 41.38 | the same text; 66.82 and 41.12 |

The 8 written tokens are no measure of writing: a step's kernels are not changed.

## What is left, for the next pass (priced, not built)

- **The delta rule of a piece**, 149.1 ms of a piece of 1,024: its three norms a position are sums
  across the workgroup inside the walk down the positions, 45 ms of it. The q̂ and k̂ norms do not
  depend on the state; taken for every position before the walk, in the same order, they would leave
  the walk the state's own work (built for runs of up to eight in the sixteenth pass, where it gave 0
  to 3%, and taken out).
- **The products of a piece** run at 2.3 to 4.2 times their multiply-adds: the linear layers' input
  156.8 ms for 67.6, the mixers' up products 63.1 for 14.9 and down products 45.5 for 15.2, the
  linear layers' output 62.2 for 22.4, the attention's q, k, v 40.0 for 16.8 and out 20.6 for 7.5. Each
  is tiles of 4 rows by 8 positions.
- **The attention by key head** itself: if the 158 ms that went are all the attention's, some 58 of its
  216.1 are left, four times its floor. Every position still reads its own 2,050 keys and values, where
  neighbouring positions choose mostly the same blocks.
- **A short piece's VRAM experts** (fewer than 512 positions) go by position: 1.26 to 1.28 us an
  (expert, position) pair with the IQ4_NL levels in workgroup memory (the sixteenth pass), where the
  experts by expert of a long piece take 0.71. A kernel by expert with the step's walk would read each
  expert once for several positions and keep a step's bits.

## The gates on this build

On this build before and after main (88ea084) was merged into it, the same each time: the unit tests
(168 passed, then 169, every line "0 failed"); the gates through a run of more than 8 positions,
which this change reaches: the 8-bit file `--batch 46` `c01cb1a95f03ab1d`; the IQ4_NL-experts file
`--batch 46` `7b1ae35bde8da98a`; the 8-bit file with a budget of 8 blocks (`--top-k 8 --batch 49`)
`ab9d8fa397960c8b`; UD-Q4_K_M `--batch 46 --long 1 --scratch-from 1` `df8e07a8ebf5956c`; Flash-Next
`--batch 46` `f6619eb5c28cdb77` and with a budget of 8 blocks `0887f49479e0968f`. Every one as before.
Not run: the gates of a token at a time and of `--batch 4`, whose runs keep ATTEND.

## Not done, not checked

- One pair of engine runs; Flash-Next's read in the engine was not timed (kbench's piece was).
- The registers at 12 query heads a key head were not taken (`kbench isa attend_group` builds 8).
- A conversation served through the server was not timed.

# The eighteenth pass: a piece's products, and its delta rule's norms

With the attention by key head, a piece of 1,024 at position 8,192 spends 662 ms up to its picks
(kbench engine). Six of the rows the seventeenth pass listed are products of one kernel, a batch's
tiles of 4 rows by 8 positions (`k::batch`): 388 ms for 144 of multiply-adds. The question: what
that gap is made of in the machine code, and which rewrite of the kernel, with every bit kept,
the machine code points to; then, the time allowing, the delta rule's norms. Two changes are kept,
each behind a switch. No control was run.

**In short:**
- **What a word of a thread's walk costs** (`kbench isa q8_batch`, the linear layers' input product,
  12,352 rows of 2,048): 16 loads, then about 230 instructions, of which 160 are the sums' own fused
  multiply-adds and multiplies, 32 the int8 weights made floats, and about 34 addresses. Every add of
  a word waits for that word's loads, asked for together just before it. After the walk, the
  halving: 129 instructions on workgroup memory and 8,704 bytes of it, in 6 dependent steps on one
  thread a (row, position).
- **Where a thread walks one or two words** (rows of 256 and 512 weights: the mixers' up products, the
  shared expert's down product), the halving is most of its work. **Built: the halving by pairs of
  threads** (`k::trade`; `KEYHOLE_TRADE=0`: as before) for rows of 512 weights or fewer: 24
  instructions on workgroup memory and 4,096 bytes. The mixers' up products 806 us for 1,155, the
  shared expert's down product 284 for 341 (kbench qforms); a piece of 1,024 up to its picks 647.23
  and 649.01 ms for 662.15 and 661.97.
- **Built: a piece's delta rule takes its norms eight positions at a time** (`k::delta_pieces`;
  `KEYHOLE_NORMS=0`: inside the walk, as before): a piece of 1,024 624.04 and 626.84 ms for 644.06
  and 647.40, a piece of 300 178.94 and 178.65 for 184.29 and 184.07.
- **The engine**: the 10,000-token chat prompt read at 997.85 tok/s for 974.44 (+2.4%); the same text.
- **Not kept**: the walk asking for the next word before this word's adds (the compiler put the
  waits back; 1 to 3%, inside the runs' spread), and the halving by pairs on longer rows (2 to 7%
  slower).

## How it was measured

```
K=engine/target/release/kbench.exe
$K isa q8_batch ROWS=12352 BLOCKS=64 PERIOD=8          # the batch's product as built, at the linear input's shape
$K isa q8_batch_up ROWS=8192 BLOCKS=8 PERIOD=1         # the mixers' up product, as built and by pairs (q8_batch_up_trade)
$K qforms 1024 5                                        # each Q8_0 product of a piece by form, the step kernel's bits checked at every position
$K rewrites delta                                       # the delta rule's forms against DELTA, every word of the output and of the state
KBENCH_MODEL=35b KBENCH_COPIES=4 [KEYHOLE_TRADE=0] [KEYHOLE_NORMS=0] $K engine 8192 N 3   # a piece of N at 8,192 up to its picks
```

The engine: as in the seventeenth pass, main (6da9918) and this build in turn in one job, both run
from the same folder outside the repository.

## The batch's product in the machine code

The kernel is compiled for one wave of 64 threads (its barriers left out by the driver): 106 VGPRs,
8,704 bytes of workgroup memory, no scratch. A thread takes every 64th word of its 4 rows, for 8
positions. One word, in the order the driver issues it:

| | instructions |
|---|---|
| loads: the 8 positions' inputs (16 bytes each), the 4 rows' weights and scales (a word each) | 16, asked for together |
| the waits | `vmcnt(15)` to `vmcnt(0)`: each add waits for the word's load it uses, the last for all |
| the sums' own: each dot4's first product, its three fused multiply-adds, the scale's fused multiply-add with its fp16 read in place | 32 `v_mul_f32`, 96 `v_fmac_f32`, 32 `v_fma_mix_f32` |
| the int8 weights made floats | 12 `v_bfe_i32`, 4 `v_ashrrev_i32`, 16 `v_cvt_f32_i32` |
| addresses and the walk | about 34 (16 `v_lshl_add_u32`) |

A thread's walk has 8 words at the linear layers' input (rows of 2,048 weights), 16 at the outputs
(4,096), 32 at the mixers' down products (8,192), 2 at the shared expert's down product (512) and 1
at the mixers' up products (256). The halving that follows (`spread`) writes the 32 sums, then adds
each (row, position)'s 64 on one thread: 63 `ds_load_2addr_b32`, 47 `ds_store_2addr_b32`, 63 adds
and 40 waits on workgroup memory, in six dependent steps, threads 32 to 63 idle; the driver zeroes the
8,704 bytes first (17 stores). On rows of 2,048 and more the walk is most of a thread's work; on rows
of 256 and 512, the halving is.

## Built: the halving by pairs of threads (`k::trade`)

At the halving's step of d (32, 16, ..., 1), threads l and l ^ d each keep half of the sums they hold
and give the other half to the other through workgroup memory, four to a load, and each adds what it is
given to what it kept: each add is the halving's (the sums of threads k and k + d, in either order),
and thread 2 s ends with (row, position) s. Each sum a thread keeps passes through an exclusive or with
a zero the compiler cannot see is zero, so that it cannot order a thread's chain of adds otherwise (the
halving in one thread's registers lost the bits for that reason, `spread`'s comment). The mixers' up
product (`kbench isa q8_batch_up` and `q8_batch_up_trade`): 129 instructions on workgroup memory to
24, 8,704 bytes to 4,096, 82 VGPRs both.

kbench qforms, a piece of 1,024 (us a matrix, each form checked for the step kernel's bits at every
position):

| product (runs a piece) | as built | by pairs everywhere | by pairs on rows of 512 or fewer (kept) |
|---|---|---|---|
| the mixers' up products, 8,192 × 256 (80) | 1,155 | 820 | **806** |
| the shared expert's down product, 2,048 × 512 (40) | 341 | 285 | **284** |
| the mixers' down products, 260 × 8,192 (80) | 552 | 592 | 545 |
| the linear layers' input, 12,352 × 2,048 (30) | 5,689 | 5,861 | 5,660 |
| the linear layers' output, 2,048 × 4,096 (30) | 2,005 | 2,126 | 2,007 |
| the attention's q, k, v, 9,216 × 2,048 (10) | 4,306 | 4,411 | 4,223 |
| the attention's output, 2,048 × 4,096 (10) | 2,014 | 2,137 | 2,009 |
| the shared expert's gate and up, 1,024 × 2,048 (40) | 444 | 502 | 432 |
| the piece's Q8_0 products, ms | 462.0 | 449.5 | **429.0** |

kbench engine, a piece at 8,192 up to its picks, `KEYHOLE_TRADE=0` and the kept form in turn: 1,024
positions 662.15 and 661.97 ms to 647.23 and 649.01; 300 positions 187.76 and 187.13 to 183.43 and
182.55.

## Built: a piece's delta rule with its norms eight positions at a time (`k::delta_pieces`)

The delta rule of a run walks its positions in order, and at each took three sums across the
workgroup (q̂'s and k̂'s norms, and its output's), each with eight barriers (`total`). The q and k
norms do not depend on the state: a run of more than 8 positions now takes its positions eight at a
time, the eight positions' sixteen sums of squares by `total`'s tree side by side before the walk down
them, their eight outputs' after it, and each q̂, k̂ and ô the same expression of its sum. A run of 8 or
fewer walks as before. Bits (`kbench rewrites delta`): every word of the output and of each copy of the
state is DELTA's, runs of 1, 2, 3, 5, 8, 9, 64 and 300, one copy and eight. kbench engine, both with the
halving by pairs, `KEYHOLE_NORMS=0` and the kept form in turn: a piece of 1,024 644.06 and 647.40 ms to
624.04 and 626.84; a piece of 300 184.29 and 184.07 to 178.94 and 178.65.

## The engine, main against this build

The 10,000-token chat prompt, the 4-bit word's settings as in the seventeenth pass:

| | main (6da9918) | this build |
|---|---|---|
| with the halving by pairs alone: the read | 10.4 s, 958.90 tok/s | 10.2 s, 977.23 tok/s |
| its pieces of 1,024, ms a layer until the picks are read | 33.6 on average | 33.0 |
| with both: the read | 10.3 s, 974.44 tok/s | **10.0 s, 997.85 tok/s** |
| its pieces of 1,024, until the picks are read | 33.9 (28.9 to 44.4) | 32.6 (27.2 to 45.1) |
| their CPU's experts | 13.2 | 13.1 |
| experts in VRAM; the text written after | 5,404; the same | 5,407; the same |

The two jobs' main differ by 1.6% between them (958.90 and 974.44).

## What is left, for the next pass (priced, not built)

- **A word's instructions**: of about 230, 160 are the sums' own; the int8 conversion (32) and the
  addresses (about 34: 8 for the positions' inputs, 12 for the rows' weights and scales, the rest the
  walk's) are a quarter. The inputs' addresses differ by a uniform offset a position, which the
  loads' scalar offset could carry.
- **The products' waits**: a word's adds wait for its own loads. Asking for the next word first was
  measured (below) and the compiler did not keep it; a walk written out two words at a time, without a
  branch between its loads and its adds, was not tried.
- **The mixers' up products** are still 806 us for 187 of multiply-adds: a thread walks one word; of
  the kernel's about 430 instructions (`kbench isa q8_batch_up_trade`), 162 are the sums' own and
  about 130 the halving's (62 selects, 36 exclusive ors, 32 adds). A thread that kept its sums in an
  order of its own from the walk on would need no selects.

## The gates on this build

On the final build (main 6da9918 merged): the unit tests (169 passed, every line "0 failed"); the
gates through a run of more than 8 positions, which both changes reach: the 8-bit file `--batch 46`
`c01cb1a95f03ab1d`; the IQ4_NL-experts file `--batch 46` `7b1ae35bde8da98a`; the 8-bit file with a
budget of 8 blocks (`--top-k 8 --batch 49`) `ab9d8fa397960c8b`; UD-Q4_K_M `--batch 46 --long 1
--scratch-from 1` `df8e07a8ebf5956c`; Flash-Next `--batch 46` `f6619eb5c28cdb77` and with a budget of 8
blocks `0887f49479e0968f`. And the gates of runs of 8 positions or fewer, which now take the delta
rule's kernel with its old walk in a branch of its own: the 8-bit file `--batch 4`
`c01cb1a95f03ab1d`, the head's cache `eed15236e4922751` ("the same bits"), Flash-Next's `back`
`2ccb92608d152a86`. Every one as before. With main (03de0a9) merged in after them: the 8-bit file `--batch 46`, its budget of 8 and Flash-Next `--batch 46` as before (the unit tests were not run again).

## Not done, not checked

- One pair on the engine for each change; Flash-Next's read was not timed (its gates ran; its
  mixers' up products, rows of 320, take the halving by pairs).
- The delta rule's chunks of 16 were not tried.
- A conversation served through the server was not timed.

# The nineteenth pass: a written pass's delta rule by a relay down its rows, and its attention by class

Qwen4-35B-A3B's 4-bit-experts file with its head as the app serves it (exact mode, drawn tokens): the
command of "A second round on reading and writing" in [qwen4-35b.md](qwen4-35b.md), the kept drawn reply of
600 tokens to the session-like prompt of 10,000, at a context of 65,536 (5,356 experts in VRAM) and at
262,144 with 16-bit keys and `--vram-gb 3.361` (1,899). The question: which of a written pass's kernels up
to its picks, at one to four positions, run furthest above the floor of their bytes at this model's shapes,
and what of that can go with every bit kept. Two changes are kept, each giving every word of the kernel it
replaces; two more were built and are not kept. No control was run.

**In short:**
- **A step's delta rule waited for its state 32 times a layer.** DELTA's thread walks its column of the
  state eight rows a round of loads, 16 rounds a walk, two walks, 32 workgroups of 128 threads a layer.
  `kbench kinds` at position 10,300: its 30 layers 0.730 ms in the step, 0.261 with the state's reads and
  writes cut out (wrong numbers), against 0.233 for the state's 126 MB at 540 GB/s.
- **Built: the delta rule by a relay down a head's rows** (`k::delta_relay`; `KEYHOLE_RELAY=0`: as before).
  A workgroup of 512 threads a value head, four a column, each holding 32 rows of its column in registers,
  all asked for at once. Sᵀk̂ and Sᵀq̂ are each one chain of fused multiply-adds down the 128 rows in order,
  as `delta_runs` writes DELTA's machine code; a group of 32 rows takes the chain from the group before it
  through workgroup memory and hands it on, so every sum is rounded as DELTA's. In the step 0.730 ms to
  0.521; the step's layers up to their picks 6.92 and 7.09 ms to 6.46 and 6.49 (`kbench engine`). The
  engine runs it for a step and for runs of up to 4 positions.
- **Built: a step's and a short run's attention by class** (`k::attend_class`, then `k::attend_join`;
  `KEYHOLE_CLASS=0`: ATTEND, as before). ATTEND's 256 threads a head are four classes of 64, each adding the
  values of every fourth position the query reads, then the classes are added; here each class is a
  workgroup of its own, so a head's values are read by four compute units, 32 values asked for at once a
  thread where ATTEND asks for 8. In the step 0.298 and 0.312 ms to 0.214 and 0.214 (both kernels, ten
  layers). The head's draft step takes it too.
- **The engine** (main `8b63c8f` and this build, the same tokens in the same passes): a pass of one position
  took its layers up to their picks from 6.15 to 5.83 ms at the word's load and from 6.03 to 5.71 at a full
  context's (on the GPU's clock), and the pass from 11.2 to 10.8 and from 13.6 to 13.3 ms. Passes of two to
  four positions gain 0 to 0.15 ms there. Written: 106.40 to 109.16 tok/s at the word's load, 84.88 to
  85.17 at a full context's, where the CPU's experts, not the GPU, set most of a pass.
- **Not kept**: a step's new state written behind its picks by a kernel of its own (the relay without its
  writes 0.25 ms shorter in the step, the writing kernel as long as they were, the pass 0.1 ms longer); the
  convolution folded into the relay (slower, and its bits moved); the indexer's product beside the
  attention's with no barrier between them (nothing); the attention by class with its scores read from
  memory in loops (slower).

## How it was measured

kbench at Qwen4-35B-A3B's shapes with the engine's four copies of the recurrent state, a step at position
10,300; each pair in turn in one rig job. The engine: `verdict` of the round, both builds from one folder,
each following the kept drawn reply, so both write the same tokens in the same passes.

```
K=engine/target/release/kbench.exe
KBENCH_MODEL=35b KBENCH_COPIES=4 [KEYHOLE_RELAY=0] [KEYHOLE_CLASS=0] $K engine 10300 N 15   # a run of N as qwen4.rs submits it
KBENCH_MODEL=35b KBENCH_COPIES=4 [KBENCH_DELTA=plain|relay|relay2|relaynowrite|cut12w|cut12wn] $K kinds 10300   # each kind alone and in the step
KBENCH_MODEL=35b KBENCH_COPIES=4 [KEYHOLE_CLASS=0] [KBENCH_AHEAD_CLASS=16] $K kinds 10300
$K rewrites delta     # DELTA, delta_runs, delta_pieces and the relays of 2, 4 and 8, every word of the output and the state
$K rewrites class     # ATTEND against the attention by class, every word of the output
$K isa delta_relay | attend_class | attend_join
```

## The delta rule by a relay (`k::delta_relay`)

`kbench kinds 10300`, the delta rule's 30 layers, ms alone and in the step (what leaving it out takes off),
each line one run of `kinds`:

| form | alone | in the step |
|---|---|---|
| DELTA (as before) | 0.580, 0.577 | 0.730, 0.730 |
| relay of 2 threads a column (64 rows each) | 0.438, 0.433 | 0.587, 0.581 |
| relay of 4 (kept) | 0.383 | 0.521 |
| DELTA without its reads and writes of the state (`cut12w`, wrong numbers) | 0.243 | 0.261 |
| and without its norms' sums (`cut12wn`, wrong numbers) | 0.206 | 0.228 |

The relay of 4 is 0.26 ms above DELTA with no state at all, about the state's 0.233 at 540 GB/s: what is
left of a step's delta rule is its bytes and the walk's fixed work. The relay of 8 (1,024 threads, 16 rows
each) took the step's layers up to their picks to 6.35 ms where the relay of 4 took 6.35 and 6.40 in the same
job: no better, and 4 is kept.

`kbench engine 10300 N 15`, ms up to the picks, `KEYHOLE_RELAY=0` and the kept build in turn, two pairs:

| run | as before | relay |
|---|---|---|
| 1 | 6.92, 7.09 | 6.46, 6.49 |
| 2 | 7.23, 7.26 | 7.15, 7.20 |
| 3 | 8.76, 8.56 | 8.72, 8.69 |
| 4 | 8.72, 8.68 | 8.65, 8.62 |

Runs of 2 to 4 gain little: there `delta_runs` already holds a thread's column in registers (with spills),
and reads it once a run. The relay serves runs of up to 4 positions (`Per::Upto(4)`); `delta_runs`, and a
prompt's pieces' `delta_pieces`, serve longer ones.

**Bits** (`kbench rewrites delta`): every word of the output and of every copy of the state the same as
DELTA's, for the relays of 2, 4 and 8, runs of 1, 2, 3, 5, 8, 9, 64 and 300 positions, one copy of the state
and eight from copy 3.

## The attention by class (`k::attend_class`, `k::attend_join`)

ATTEND takes a workgroup of 256 threads a head and position: thread `lane` adds, for dims `lane % 64`, the
values of the positions `lane / 64`, `lane / 64 + 4`, ... of each chunk of 256 the query reads, in order,
eight values asked for at once; then the four classes are added by a tree (0 and 2, 1 and 3, then the two),
divided by the exponentials' sum and gated. 16 workgroups a step at this model's shapes, each reading its key
head's 2 MB of values (32-bit) or 1 MB (16-bit) through its one compute unit.

`attend_class` takes a workgroup of 64 threads a head, class and position (64 a step): each workgroup reads
the head's scores (ATT_SCORES's, as ATTEND does for a step and a short run) into workgroup memory, takes
their maximum (exact in any order) and the 256 lanes' sums of exponentials, each lane's as ATTEND's thread
adds them, then FOLD's tree; its thread `d` adds the values of its class as ATTEND's thread `64 r + d` does,
32 asked for at once. `attend_join` adds a head's four classes by ATTEND's tree, each step through workgroup
memory, and divides and gates as ATTEND does.

The machine code shows why each step of that tree goes through workgroup memory (`kbench isa attend_join`):
written as `(p0 + p2) + (p1 + p3)` in registers, the driver added `((p2 + p0) + p1) + p3`, and 28% of the
output's words differed. It also showed that ATTEND's tail computes `s · 1 / (sum · (1 + e^-gate))`, one
reciprocal, which `attend_join` compiles alike.

`kbench kinds 10300`, the attention's kernels in the step (ten layers), ms:

| | ATT_SCORES | the rest | sum |
|---|---|---|---|
| ATTEND | 0.202, 0.204 | 0.298, 0.312 | 0.500, 0.516 |
| by class, 16 values asked for at once | 0.168, 0.188 | 0.252 + 0.022, 0.241 + 0.014 | 0.442, 0.443 |
| by class, 32 at once (kept) | 0.165, 0.168 | 0.198 + 0.016, 0.202 + 0.012 | 0.379, 0.382 |

**Bits** (`kbench rewrites class`): every word of ATTEND's output at 16 and 24 query heads over 2 key heads,
keys and values in 32 and 16 bits, runs of 1, 2, 3, 4 and 8 positions at 100 (dense), 1,990 to 2,047 (across
the budget's edge), 8,000, 9,100, 10,300 and 10,391 (sparse): 36 of 36.

## Built and not kept

- **A step's new state written behind its picks.** With its reads and writes of the state cut out
  (`KBENCH_DELTA=relaynowrite`, wrong numbers) the relay took 0.307 and 0.308 ms of a step's 30 layers in the
  step for 0.514 and 0.523: its writes of 2 MB a layer are 0.2 ms of a step up to its picks. So the relay
  left each value head's terms of the update (Sᵀk̂ and v of each column, k̂, β, the decay, 1.5 KB a head) in
  place of its writes, and a kernel of its own wrote the new state from them, by the relay's statement,
  after the shared expert, where the GPU waits for the CPU's experts (steps alone; not where a checking run
  goes in halves, whose second half reads the state the first leaves before the first's VRAM experts run).
  Every word of the output and the state the relay's (32 and 48 value heads, one copy and four). In the step
  the relay took 0.285 ms for 0.533 and the writing kernel 0.526 (0.257 alone): the writes cost as much
  behind the picks. `kbench engine`: up to the picks 6.29 and 6.21 ms for 6.36 and 6.28, the shared and
  VRAM experts 2.46 and 2.43 for 2.01 and 1.99. The engine at the word's load, this build first: a pass of
  one position's layers up to their picks 5.72 ms for 5.84, its shared and VRAM experts 2.37 for 1.96, the
  GPU idle until the CPU's sums 0.62 for 0.83, the pass 11.0 for 10.9 ms; written 107.95 tok/s for 107.73.
  Backed out (`docs/negative-results.md`). At a full context's load, where the GPU waits 3 ms a pass for
  the CPU's sums, it was not timed.
- **The convolution folded into the relay** (each thread computing its column's q, k and v channels by
  CONV's statements and leaving CONV's window, so that a run of up to 4 has no convolution kernel): the step's
  layers up to their picks 6.60 and 6.78 ms for 6.45 and 6.59 without it, and the bits moved: of a step's
  output 1,210 of 4,096 words, of its state 43,390 of 524,288 (the window's the same). In the larger kernel
  the driver compiled CONV's sum of four products or its silu otherwise.
- **The indexer's q and k product right after the attention's, with no barrier between them**: a buffer of
  the layer's own for its output, which nothing before it in the run used, so that wgpu (which puts a barrier
  before a dispatch that writes a buffer used before in the command buffer) puts none and the card may run
  the two side by side. A step 6.34 and 6.32 ms for 6.35 and 6.40, a run of 2 7.04 and 7.11 for 7.06 and 7.09.
- **The attention by class reading its scores from memory in loops** (its first form): a step 6.91 and 6.84
  ms for 6.47 and 6.68, a run of 2 7.59 and 7.62 for 7.21 and 7.17; each class's maximum, lanes' sums and
  numerators waited for memory once a score. With the scores read once into workgroup memory it is the kept
  form.

## The engine

The round's like-for-like command (`verdict.sh` in the scratch folder of the study: `run` of the 4-bit-experts
file with its head's 4-bit copy, 16 GB of RAM, `KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1
KEYHOLE_TIMES=1`, following the kept drawn reply with `--follow`, 600 tokens after the 10,000-token
session-like prompt; at a full context's load also `KEYHOLE_KV16=1 --ctx 262144 --vram-gb 3.361`). Main
(`8b63c8f`) and this build, both executables run from one folder, in turn in one rig job a load; every run
wrote the same tokens in the same passes. ms a pass by the positions its checking run had, all of it (on the
GPU's clock: the layers up to their picks; the GPU idle until the CPU's sums):

| positions (passes) | word's load, main | this build | full context's, main | this build |
|---|---|---|---|---|
| 1 (248; 256) | 11.2 (6.15; 0.76) | **10.8** (5.83; 0.71) | 13.6 (6.03; 3.12) | **13.3** (5.71; 3.11) |
| 2 (125; 118) | 15.0 (6.66; 1.55) | **14.6** (6.56; 1.23) | 18.8 (6.51; 5.49) | 19.7 (6.36; 6.60) |
| 3 (41; 41) | 17.4 (7.73; 2.42) | 17.1 (7.72; 2.20) | 22.0 (7.53; 7.58) | 21.8 (7.39; 7.49) |
| 4 (9; 13) | 18.3 (8.63; 1.41) | 18.2 (8.65; 1.35) | 27.6 (8.38; 11.31) | 27.4 (8.25; 11.40) |
| written, tok/s | 106.40 | **109.16** | 84.88 | **85.17** |
| read, tok/s | 1,029.08 | 1,030.10 | 852.50 | 855.63 |

This build ran first in both jobs. Per written token on the GPU's clock the layers up to their picks took
4.06 to 3.93 ms at the word's load and 4.05 to 3.89 at a full context's. At a full context's load the CPU's
experts set the pass: their time in passes of two positions was 6.59 ms a pass in main's run and 7.73 in
this build's, which the GPU waited for (5.49 against 6.60). An earlier pair with the relay alone (`b494965`,
main first) took a pass of one position's layers up to their picks from 6.15 to 5.92 ms and from 6.04 to
5.84, the pass from 11.3 to 11.2 and from 13.6 to 13.9 ms, written 104.40 to 104.79 and 83.97 to 82.36
tok/s, with the CPU's experts 3.71 and 4.15 ms a pass of one position at the full context's load. In a
later job at the word's load this build, run second, wrote 107.73 tok/s, a pass of one position 10.9 ms
(5.84 up to the picks). The final code (`3d1eb0f`, the same engine) against main at the word's load, main
first: 104.39 tok/s for main, 108.15 for this build; a pass of one position 11.6 ms (6.16 up to the picks)
for 11.1 (5.84), of two 15.0 (6.68) for 14.6 (6.55), of three 17.1 (7.77) for 16.9 (7.70), of four 18.6
(8.40) for 18.5 (8.68). In both pairs of this engine against main at the word's load, a pass of one
position's layers up to their picks took 0.32 ms less on the GPU's clock, a written token's 0.13.

## The gates

On this build's engine (`fc98ded`; the code after it changes kbench, comments and the unit tests only), each
recorded hash: Qwen4-35B-A3B's 4-bit-experts file `7b1ae35bde8da98a` a token at a time and with `--batch 46`,
with experts moving `8186ed5c33755dce` twice; its 8-bit file `c01cb1a95f03ab1d` a token at a time, with
`--batch 4` and `--batch 46`, its head's cache `eed15236e4922751` filled by the chains and in runs of 8, the
GPU's ten best the CPU's at 282 of 282 draft steps, the written reply `46df262d3e0cafc5`, the budget of 8
`ab9d8fa397960c8b`; UD-IQ4_XS `ccedd55e2892fec9`; UD-Q5_K_M `bca5f6ec7b18dfa3`; UD-Q4_K_M with experts moving
`1473da52e9df4fdb` twice; Flash-Next `f6619eb5c28cdb77` a token at a time and with `--batch 46`, `back`
`2ccb92608d152a86`, the budget of 8 `0887f49479e0968f`; every pick the lab's in each `verify`. `cargo test`
on the final code: 173 passed, every line "0 failed". `kbench rewrites delta` and `rewrites class`: the same
bits. Not run: UD-Q4_K_XL, UD-Q5_K_XL, UD-Q6_K_XL, the long pieces by expert, Flash-Next with experts
moving, `KEYHOLE_LATE=0`, the tokenizer and chat format (untouched).

## Not done, not checked (the nineteenth pass)

- One pair of runs a load for the final build; the written speeds' differences at a full context's load are
  inside what the CPU's experts move from run to run.
- The head's draft step by class was not timed alone (its share is in the passes' drafting).
- A long context: the attention by class reads a head's 2,051 positions at most past the indexer's budget,
  the same at any depth; the indexer's scores and choice, which grow with the context, were not looked at.
- Flash-Next's speed was not timed (its delta rule and attention take both changes; its gates ran).
- The relay for runs of 5 to 8 positions was not tried; the state written behind the picks was timed at
  the word's load only.

# The twentieth pass: a short run's mixers' down products asking ahead, and the delta rule's relay with a run's norms outside its walk

Qwen4-35B-A3B's 4-bit-experts file with its head as the app serves it, as in the nineteenth pass. The
question: what is left above the floor of a written pass's kernels up to its picks, at one position and at
two to four, and what of it goes with every bit kept. Two changes are kept, each giving every word of the
kernel it replaces; four more were measured and are not kept. No control was run.

**In short:**
- **Where a step's time above its floor is now** (`kbench kinds 10300`, ms of a step in the step): the
  router's bf16 product 0.279 (floor 0.078), its picks 0.185, the indexer's five kernels 0.354 (floor
  0.073), the two write-backs 0.179 (floor 0.023), the delta rule 0.512 (floor 0.233). Each small kernel
  is a few microseconds that a dispatch after the one before it pays for, forty times a step; none is
  far above what its dispatch and its waits on memory cost. Nothing here was found that takes 0.4 ms off
  a step with its bits kept.
- **Where a run of 4 goes past a step** (`kbench step 10300 4`, timestamped, ms of the layers): the
  mixers' two down products of 260 rows by 8,192 0.475 and 0.479 to 0.811 and 0.812; the delta rule
  0.597 to 1.399; the attention's scores and sums 0.297 and 0.390 to 0.767 and 0.581; the linear layers'
  input 1.666 to 1.910.
- **Built: a run of 3 and 4 asks ahead in the mixers' down products** (`k::ahead`, qwen4.rs
  `AHEAD_ROWS`; `KEYHOLE_QUAD_AHEAD=0`: as before). A Q8_0 product of 300 rows or fewer takes a run of 3
  and 4 with the walk a run of 2 has, four steps asked for at once: a thread walks 32 steps of its row of
  8,192, and 260 workgroups are too few for one's wait on memory to hide behind the others'. The same
  fused multiply-adds in the same order. Runs of 7 and 8, which take the kernel of 4 (two workgroups a
  row), take it too.
- **Built: the delta rule's relay takes a run's norms and inputs outside its walk** (`k::delta_relay`;
  `KEYHOLE_HOIST=0`: `k::delta_relay_each`, as before). Four positions at a time, their q̂ and k̂ first,
  each norm by one group of 128 threads with DELTA's tree in a part of workgroup memory of its own, so
  that the groups take up to four norms at once; their v, β and decay read and computed once; then the
  walk down the positions with only the two relays and the update; then the outputs' norms, a group a
  position. A step has 29 barriers where it had 37 (its q̂ and k̂ side by side), each further position of
  a run 10 where it had 37, and a run's inputs are asked for once.
- **The engine** (main `84b5b16` and this build, the same tokens in the same passes): at the word's
  load, two jobs with the builds in either order, the layers up to their picks took 0.21 ms less a pass of three positions (7.49 for 7.70 and 7.69), 0.36 and 0.24 less a pass
  of four, 0.05 less a pass of two and the same a pass of one (5.84); the CPU's experts set those passes
  there, and the written speed went with the place in the job (113.05 and 113.31 tok/s first, 111.47 and
  112.79 second; this build 111.47 and 113.31). At a full context's load, this build second: 94.38 to
  95.38 tok/s written, passes of two to four 0.3 to 0.4 ms shorter.
- **Not kept** (`docs/negative-results.md`): a step's state written over the copy it read (nothing), a
  short run's products with 2 or 4 rows a workgroup (slower), runs of 3 and 4 asking ahead in every
  product of up to 2,048 rows (nothing), the relay of Sᵀq̂ carrying the next position's Sᵀk̂ (slower).

## How it was measured

kbench at Qwen4-35B-A3B's shapes with the engine's four copies of the recurrent state, at position 10,300;
each pair in turn in one rig job. The engine: the round's `verdict`, both builds from one folder, each
following the kept drawn reply, so both write the same tokens in the same passes.

```
K=engine/target/release/kbench.exe
KBENCH_MODEL=35b KBENCH_COPIES=4 $K step 10300 N            # every kernel of a run of N timestamped
KBENCH_MODEL=35b KBENCH_COPIES=4 $K kinds 10300             # each kind alone and in the step
KBENCH_MODEL=35b KBENCH_COPIES=4 [KEYHOLE_HOIST=0] [KEYHOLE_QUAD_AHEAD=0] $K engine 10300 N 15   # a run of N as qwen4.rs submits it
KBENCH_MODEL=35b KBENCH_COPIES=1|4 $K engine 10300 1 15     # the state in place (1 copy) or the ring's next copy
KBENCH_MODEL=35b KBENCH_COPIES=4 KBENCH_QUAD_ROWS=1|2|4 [KBENCH_PAIR_ROWS=1|2|4] $K engine 10300 4|2 15
KBENCH_MODEL=35b KBENCH_COPIES=4 KBENCH_QUAD_AHEAD=0|300|2048 $K engine 10300 4 15
$K rewrites delta     # DELTA against delta_runs, delta_pieces, the relay a position at a time and the relays of 2, 4 and 8
```

## A run of 3 and 4's mixers' down products asking ahead (`k::ahead`)

`kbench engine 10300 4 15`, ms of a run of 4's layers up to their picks, one job (the kept relay in all):

| products asking ahead | | |
|---|---|---|
| none (as before) | 8.65 | 8.64 |
| of 300 rows or fewer: the mixers' down products (kept) | 8.49 | 8.38 |
| of 2,048 rows or fewer: also the linear layers' and attention's output products, the shared expert's | 8.65 | |

In a later job, with the kept relay, `KEYHOLE_QUAD_AHEAD=0` and the kept build in turn, two pairs: a run of
4 8.61 and 8.52 ms for 8.34 and 8.48; a run of 3 8.36 and 8.40 for 8.33 and 8.37.

**Bits**: the same logits hash in kbench either way (`step 2: the logits hash to 149659cb9b8a3d35` for a
run of 4, with each form); the walk is the one a run of 2 has had since the ninth pass, whose bits
`kbench rewrites products` checks; the engine's gates below.

## The delta rule's relay with a run's norms and inputs outside its walk

`k::delta_relay_each` (the nineteenth pass's relay) takes, for each position of a run in turn, q's norm,
then k's, each by DELTA's tree over the first group's 128 threads (8 barriers each), reads the position's
q, k, v and gates from memory, relays Sᵀk̂ down the four groups, updates, relays Sᵀq̂, writes the copy of
the state, then the output's norm (8 more barriers): 37 barriers and a round trip to memory a position.
The kept form takes the run four positions at a time: every group of 128 threads takes a norm of its own in
a part of workgroup memory of its own (a step's q̂ and k̂ side by side; a run of 4's eight norms in two
rounds), the positions' v, β and decay are read and computed once, then the walk does the relays and the
update alone, each output's Sᵀq̂ kept in workgroup memory, and then the outputs' norms a group a position.
Every statement is the one it was, on the same values.

`kbench engine 10300 N 15`, ms up to the picks, the kept form and the relay a position at a time
(`KEYHOLE_HOIST=0`) in turn:

| run | a position at a time (`KEYHOLE_HOIST=0`) | kept |
|---|---|---|
| 1 | 6.47, 6.56 | 6.61, 6.45 |
| 2 | 7.32, 7.17 | 7.18, 7.08 |
| 3 | 8.29, 8.41 | 8.15, 8.26 |
| 4 | 8.56, 8.47 | 8.41, 8.45 |

Runs of 2 to 4 gain 0.05 to 0.14 ms; a step, inside the runs' spread. An earlier job: a step 6.44 for 6.59, a
run of 2 7.14 for 7.27, a run of 4 8.55 for 8.60.

**Bits** (`kbench rewrites delta`): every word of the output and of every copy of the state the same as
DELTA's, for the kept relay of 2, 4 and 8 threads a column, runs of 1, 2, 3, 5, 8, 9, 64 and 300 positions,
one copy of the state and eight from copy 3.

## Not kept

- **A step's state written over the copy it read** (a step's writes over its own copy in place of the
  ring's next copy; `KBENCH_COPIES=1`, where every position writes in place, against 4): a step's layers up
  to their picks 6.45 and 6.48 ms for 6.54 and 6.39. The card writes 2 MB a layer as fast either way. Not
  built: a step would need its own place in the ring (a checking run's second half must not write over the
  first half's last copy).
- **A short run's products with several rows a workgroup** (PRODUCT's R rows `period` apart, so that a load
  of a position's input serves them all): a run of 4 8.80 and 8.91 ms (2 rows) and 9.01 and 8.94 (4 rows)
  for 8.73 and 8.68 with one; a run of 2 7.78 (2 rows) and 8.08 (4 rows) for 7.23. The same logits.
- **Runs of 3 and 4 asking ahead in every Q8_0 product of 2,048 rows or fewer**: 8.65 for 8.65 with none.
- **The relay of Sᵀq̂ carrying the next position's Sᵀk̂** (both read the state the position leaves, so a
  run has one relay a position and one more): the same bits, and in one job a run of 4 8.77 and 8.61 for
  7.86 with the kept form and 8.57 a position at a time, a run of 2 7.40 for 7.18 and 7.43, a step 6.65 for
  6.51.

## Priced, not built

A pass of one position is the GPU's: in the engine's runs below its CPU waited 7.13 ms of a pass's 10.5 for
the picks and computed its experts in 0.92 to 1.03, so what comes off a step's way to its picks comes off
the pass. These are what is left on that way, each with every bit kept:

- **h′ and the picks written into RAM by their kernels** (the mixer's output kernel and the picks writing
  to a buffer in RAM the GPU writes as storage, `Gpu::host_storage`, where the hand-off copies them after
  the picks today): the hand-off's two copies and their barriers a layer, 0.159 ms of a step's 40 layers
  timestamped (`kbench step`), stamps included. Every way a run binds `picked` (halves, pairs, the head's
  checking run) would bind the buffer in RAM.
- **The picks off the GPU's way to the CPU**: the CPU could find a step's picks itself from the router's 257
  logits (copied to RAM in place of the picks), the same comparisons, while the GPU's pick kernel runs
  behind the hand-off for the VRAM experts' list; the weights would still come from the GPU's kernel, the
  CPU's experts' sums waiting for them only at their end. 0.185 ms of a step's picks off the path up to
  them; it touches every kind of run (halves, pairs, the head) and the never-waiting rules.
- **The router's product and its picks in one dispatch** (the last of the product's workgroups to finish
  takes the picks): one dispatch after another less a layer, some 1 to 2 us, 0.05 to 0.08 ms a step.
- **The indexer's choice's two later rounds by ranks**: where the first round's bin holds a few hundred
  scores, each held score's rank among them by counting, in place of two rounds of 1,024 bins and their
  sums of 21 barriers each; some 2 to 3 us of each of ten layers.
- **A short run's VRAM experts by expert** (positions that pick one expert reading its weights once): at
  the word's load the GPU waits for the CPU's sums after its experts in passes of 2 to 4 positions (1.2 to
  2.0 ms a pass), so a shorter GPU part there would mostly lengthen that wait. Not tried.

## The engine

The round's like-for-like command, as in the nineteenth pass (`verdict.sh` in the scratch folder of the
study: `run` of the 4-bit-experts file with its head's 4-bit copy, 16 GB of RAM, `KEYHOLE_HALVES=0
KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_TIMES=1`, following the kept drawn reply with `--follow`, 600
tokens after the 10,000-token session-like prompt; at a full context's load also `KEYHOLE_KV16=1 --ctx
262144 --vram-gb 3.361`). Main (`84b5b16`) and this build (`fbbd4c7`; the code after it takes out the relay
that was not kept and changes kbench, the unit tests and documents only), both executables run from one
folder, in turn in one rig job; every run wrote the same tokens in the same passes. ms a pass by the
positions its checking run had (on the GPU's clock: the layers up to their picks; the GPU idle until the
CPU's sums), at the word's load, two jobs, main first in the first and this build first in the second:

| positions (passes) | main | this build | this build | main |
|---|---|---|---|---|
| 1 (248) | 10.5 (5.83; 0.69) | 10.6 (5.84; 0.76) | 10.5 (5.84; 0.66) | 10.5 (5.85; 0.69) |
| 2 (125) | 14.1 (6.55; 1.17) | 14.4 (6.51; 1.36) | 14.0 (6.50; 1.08) | 14.1 (6.56; 1.10) |
| 3 (41) | 16.1 (7.70; 1.63) | 16.4 (7.49; 2.05) | 16.4 (7.49; 2.03) | 16.2 (7.69; 1.75) |
| 4 (9) | 17.8 (8.57; 1.05) | 17.3 (8.21; 0.92) | 17.3 (8.25; 0.93) | 18.0 (8.49; 1.34) |
| written, tok/s | 113.05 | 111.47 | 113.31 | 112.79 |
| read, tok/s | 1,029.17 | 1,026.04 | 1,024.60 | 1,025.51 |

On the GPU's clock the layers up to their picks took 0.21 ms less a pass of three positions in both jobs
(7.49 for 7.70 and 7.69), 0.36 and 0.24 less a pass of four, 0.04 and 0.06 less a pass of two, and a pass of
one as long (5.84 for 5.83 and 5.85): the relay's fewer barriers did not show on a step in the engine. The
passes did not follow: at the word's load the CPU's experts set a checking run's layers, and the GPU's wait
for their sums grew by what its part lost (a pass of three: 2.05 and 2.03 ms against 1.63 and 1.75), with
the CPU's experts that RAM holds at 3.08 and 3.01 ms a pass of three in this build's runs against 2.55 and
2.70 in main's. The written speed went with the order of the runs, not the build: the first run of each job
wrote faster (113.05 and 113.31 tok/s for 111.47 and 112.79).

At a full context's load (one job, main first; this build's final code, `2e83754`):

| positions (passes) | main | this build |
|---|---|---|
| 1 (256) | 12.1 (5.71; 2.27) | **12.0** (5.71; 2.23) |
| 2 (118) | 17.3 (6.36; 4.53) | **17.0** (6.31; 4.46) |
| 3 (41) | 20.9 (7.37; 6.82) | **20.5** (7.13; 6.92) |
| 4 (13) | 23.4 (8.24; 7.46) | **23.1** (7.95; 7.51) |
| written, tok/s | 94.38 | **95.38** |
| read, tok/s | 865.43 | 853.82 |

Here too the layers up to their picks lost 0.24 and 0.29 ms a pass of three and four positions, 0.05 of two,
nothing of one; the passes of two to four took 0.3 to 0.4 ms less, and the written speed was 1.1% higher
with this build in the second place of the job. The read moved with the place (the build's reading is
unchanged: a prompt's pieces of more than 8 positions, nearly all of a read, take neither change).

## The gates

On the final code's engine (`2e83754`), each recorded hash (`gates.sh` and `gatecheck.py` of the study's
scratch folder): Qwen4-35B-A3B's 4-bit-experts file `7b1ae35bde8da98a` a token at a time and with `--batch
46`, with experts moving `8186ed5c33755dce` twice; its 8-bit file `c01cb1a95f03ab1d` a token at a time, with
`--batch 4` and `--batch 46`, its head's cache `eed15236e4922751` filled by the chains and in runs of 8, the
GPU's ten best the CPU's at 282 of 282 draft steps, the written reply `46df262d3e0cafc5`; UD-IQ4_XS
`ccedd55e2892fec9`; UD-Q5_K_M `bca5f6ec7b18dfa3`; UD-Q4_K_M with experts moving `1473da52e9df4fdb` twice;
every pick the lab's in each `verify`. Flash-Next `f6619eb5c28cdb77` a token at a time and with `--batch 46`, every pick the lab's. `cargo
test` on the final code: 174 passed, every line "0 failed". `kbench rewrites delta`: the same bits. Not run:
UD-Q4_K_M a token at a time and its long pieces, UD-Q4_K_XL, UD-Q5_K_XL, UD-Q6_K_XL, the budget of 8,
Flash-Next with experts moving and `back`, `KEYHOLE_LATE=0`, the tokenizer and chat format (untouched).

## Not done, not checked (the twentieth pass)

- The kbench pairs of the relay are a few runs each; a run of `kbench engine` moves by 0.1 to 0.3 ms from
  one invocation to the next.
- Flash-Next's speed was not timed (its delta rule takes the kept relay; its mixers' down products have
  324 rows and keep their walk; its gates: `f6619eb5c28cdb77` a token at a time and with `--batch 46`).
- Runs of 7 and 8 (a prompt's last short piece) take the product asking ahead in its kernel of 4 and were
  not timed.

# A written pass's hand-off without its copies

Qwen4-35B-A3B's 4-bit-experts file with its head as the app serves it, as in the nineteenth and twentieth
passes. The question: what of a layer's hand-off between the GPU and the CPU can go, with every bit kept. Up
to now the GPU copied every position's h′ and picks from VRAM into RAM after the picks (two copies and their
barriers), set the CPU's event, and later waited for the CPU's event and copied the CPU's sum from RAM into
VRAM for the next layer's first kernel. The twentieth pass priced the first two copies at 0.159 ms of a
step's 40 layers on the GPU's clock. Two changes are kept; seven more forms were measured and are not kept.

**In short:**
- **Getting h′ and the picks into RAM costs the card some 4 to 5 us a layer however it is done**, and the
  cost moves to another column of the pass's account each time. Copied, as before: in the layers up to the
  picks. Written by the picks' kernel into memory the card caches: in the barrier that makes them visible to
  the CPU, which writes the card's cache back (the CPU sees its picks 4.4 to 5.0 us after the run's quickest
  layer, where it saw them 1.1 to 1.6 us after). Written into memory the card does not cache
  (`Gpu::host_word`): in the picks' kernel itself, which waits for its writes (2.3 us a layer for the picks
  alone, 5 with h′). So the copies' time did not come off whole.
- **Built: the picks write themselves, and h′ only where the CPU computes one of a position's picks, into
  the hand-off's memory in RAM** (`k::pick_host`, `Layer::hand`; `KEYHOLE_HAND=0`: the copies, as before).
  The memory is the kind the card caches (`Gpu::host_storage`); the event's barrier covers the kernels'
  writes (`Gpu::signal_cpu_written`). Where VRAM holds all eight of a position's picks, 25.6 of 40 layers a
  pass at the word's load, the CPU reads none of its h′ and none goes over the link. A run that records,
  keeps the router's scores or a trace has every h′ copied, as before.
- **Built: the CPU writes its sum straight into the next layer's input in VRAM** (`Qwen4::cpu_bar`, VRAM the
  CPU writes through the card's BAR, `Gpu::vram_mapped`; `KEYHOLE_JOIN=0`: into RAM, and the join copies it
  in, as before). The join is the event's wait alone, its barrier now for the kernels after it
  (`Gpu::wait_for_cpu_kernels`). Where the CPU has nothing to compute, the GPU waited 3.2 and 3.5 us a layer
  for its sum where it waited 4.3 (main) and 4.9 and 5.1 (with the first change alone).
- **The engine** (main `347f364` and this build, the same tokens in the same passes): at the word's load,
  main, this build, main in one job, written 115.78, **117.29**, 115.54 tok/s, a pass of one position 10.3,
  10.2, 10.4 ms, of two 13.7, 13.5, 13.7; at a full context's load, main, this build, main: written 95.47,
  **97.01**, 96.36 tok/s, a pass of one position 12.0, 11.9, 11.9 ms, of two 17.0, 16.7, 16.9 (in an earlier
  job with this build first and third, 97.99 and 95.99 against 93.53: the place in the job moved more than
  the build). On the GPU's clock at the word's load a pass of one position's layers up to their picks took 5.77 ms for
  5.83 and 5.84, their shared and VRAM experts 1.91 for 1.95. The read is unchanged (a prompt's pieces take
  neither change).
- **Not kept** (`docs/negative-results.md`): the hand-off's memory of the kind the card does not cache, with h′
  written by the picks' kernel, by hc_ffn_up's kernel, or only where the CPU needs it; every h′ copied by the
  picks' kernel, or written by hc_ffn_up's kernel, into cached memory; a barrier for the hand-off's buffer
  alone, and for cpu_in alone at the join. Each moved the copies' time and kept it, or was inside the spread.

## How it was measured

The round's like-for-like command, as in the nineteenth pass (`verdict.sh` in the scratch folder of the study:
`run` of the 4-bit-experts file with its head's 4-bit copy, 16 GB of RAM, `KEYHOLE_HALVES=0
KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_TIMES=1`, following the kept drawn reply with `--follow`, 600
tokens after the 10,000-token session-like prompt; at a full context's load also `KEYHOLE_KV16=1 --ctx 262144
--vram-gb 3.361`), every executable run from one folder. The forms of the hand-off were built one at a time,
each run against the copies (`KEYHOLE_HAND=0`) by a variable in turn in one job, the same executable. The
per-layer numbers are the engine's hand-off account (`Times::hand_report`, us a layer, runs of one position):
up to the picks, the GPU's shared and VRAM experts, the GPU idle until the CPU's sum, and the way there (the
CPU seeing its picks, counted from the run's quickest layer).

## The forms of the hand-off into RAM

At the word's load, us a layer of a run of one position, the layers where the CPU computes no expert (25.6 a
run) and one (9.6 a run); and ms a pass of one position on the GPU's clock. Each line is one run; the lines
of one job are together, the copies in each:

| form | up to the picks | the GPU's experts | the way there | a pass: up to the picks; experts; idle | written, tok/s |
|---|---|---|---|---|---|
| the copies, as before | 146.1, 145.7 | 50.7, 47.3 | 1.3, 1.5 | 5.84; 1.95; 0.56 | 115.02 |
| every h′ by the picks' kernel, cached memory | 145.5, 144.8 | 49.6, 46.2 | 4.8, 4.8 | 5.81; 1.91; 0.62 | 114.78 |
| every h′ by the picks' kernel, uncached memory | 151.4, 150.8 | 45.3, 42.0 | 0.7, 0.9 | 6.05; 1.74; 0.59 | 115.26 |
| the copies, as before | 146.3, 145.7 | 50.7, 47.3 | 1.5, 1.6 | 5.84; 1.95; 0.66 | 114.17 |
| every h′ by hc_ffn_up's kernel, uncached memory | 153.5, 152.9 | 45.7, 42.2 | 0.6, 0.7 | 6.13; 1.75; 0.63 | 111.91 |
| every h′ by hc_ffn_up's kernel, cached memory | 144.9, 144.2 | 50.0, 46.5 | 4.9, 5.0 | 5.78; 1.92; 0.54 | 116.58 |
| the copies, as before | 146.2, 145.7 | 50.7, 47.2 | 1.1, 1.3 | 5.84; 1.95; 0.59 | 114.84 |
| h′ where the CPU needs it, uncached memory | 148.5, 150.7 | 45.3, 41.9 | 0.6, 0.6 | 5.97; 1.74; 0.63 | 115.42 |
| h′ where the CPU needs it, cached memory (kept) | 144.7, 145.1 | 49.2, 46.2 | 4.4, 4.8 | 5.79; 1.90; 0.55 | 116.40 |

The copies sat in the layers up to the picks, and their barrier to the CPU wrote the card's cache back. In
uncached memory that barrier is short (the GPU's experts 5 us a layer shorter), but the kernel that writes
waits for its writes over the link: 2.3 us a layer for the picks alone, 5 with h′, 7 when hc_ffn_up's 2,048
workgroups each wrote a word of it. In cached memory the kernels write as fast as into VRAM, and the barrier
writes the card's cache back, which the CPU waits for (the way there 3 to 3.5 us longer) while the GPU goes on.
At a full context's load, where the CPU's experts set more of a pass, uncached memory lost as well (both with
the second change, one job): 95.10 tok/s written, a pass of one position 12.2 ms (5.90; 1.51; 2.43), against
97.06 and 11.8 ms (5.69; 1.68; 2.16) with cached memory. There the kept form against the copies (both with the
second change, the copies first and last in one job) wrote 95.45 tok/s against 94.91 and 96.49, a pass of one
position 12.0 ms against 12.1 and 11.9: inside the spread. Its gain is at the word's load, where the GPU sets
the pass.

## The CPU's sum into VRAM

With the first change in place, this build and `KEYHOLE_JOIN=0` in turn, one job a load: ms a pass of one
position (up to the picks; experts; the GPU idle until the CPU's sums), and us a layer of a run of one
position where the CPU computes no expert (the GPU idle) and one (the CPU's part, the GPU idle):

| load | this build | `KEYHOLE_JOIN=0` |
|---|---|---|
| the word's: a pass of one position | 10.3 (5.78; 1.91; 0.56) | 10.3 (5.79; 1.90; 0.59) |
| the word's: no expert; one | 3.5; 47.8, 15.0 | 5.1; 48.3, 14.2 |
| the word's: written, tok/s | 116.57 | 115.70 |
| a full context's: a pass of one position | 11.8 (5.69; 1.68; 2.16) | 12.1 (5.69; 1.68; 2.35) |
| a full context's: a pass of two | 16.8 (6.28; 2.15; 4.32) | 17.0 (6.28; 2.14; 4.53) |
| a full context's: no expert; one | 8.4; 44.7, 10.6 | 9.0; 50.0, 15.8 |
| a full context's: written, tok/s | 97.06 | 95.64 |

This build ran before `KEYHOLE_JOIN=0` in both jobs. The CPU writes 8 KB a position through the BAR where it
wrote them into RAM; the GPU no longer copies them in before the next layer's first kernel, which reads them in
VRAM. At the full context's load the CPU's part of a layer with one expert was 44.7 us against 50.0, its
experts 41.0 against 46.1; why was not looked into.

## The engine

Main (`347f364`) and this build (`62683fa`; the code after it changes comments and documents only), both
executables run from one folder, in turn in one rig job a load (two at the full context's); every run wrote the same tokens in the same
passes. ms a pass by the positions its checking run had, all of it (on the GPU's clock: the layers up to their
picks; their shared and VRAM experts; the GPU idle until the CPU's sums):

| positions (passes) | word's load: main | this build | main |
|---|---|---|---|
| 1 (248) | 10.3 (5.83; 1.95; 0.53) | **10.2** (5.77; 1.91; 0.52) | 10.4 (5.84; 1.95; 0.55) |
| 2 (125) | 13.7 (6.51; 2.64; 0.86) | **13.5** (6.43; 2.60; 0.80) | 13.7 (6.50; 2.64; 0.87) |
| 3 (41) | 15.7 (7.48; 3.28; 1.39) | **15.4** (7.40; 3.19; 1.26) | 15.6 (7.46; 3.28; 1.39) |
| 4 (9) | 17.3 (8.25; 3.99; 1.00) | 17.3 (8.04; 3.91; 1.33) | 17.2 (8.24; 3.99; 0.96) |
| written, tok/s | 115.78 | **117.29** | 115.54 |
| read, tok/s | 1,028.95 | 1,028.67 | 1,029.07 |

| positions (passes) | full context's load: this build | main | this build |
|---|---|---|---|
| 1 (256) | **11.8** (5.69; 1.68; 2.11) | 12.2 (5.71; 1.72; 2.38) | **11.9** (5.69; 1.68; 2.20) |
| 2 (118) | **16.5** (6.28; 2.15; 4.13) | 17.6 (6.32; 2.19; 4.96) | **17.1** (6.27; 2.15; 4.31) |
| 3 (41) | **19.6** (7.09; 2.55; 6.27) | 20.9 (7.13; 2.58; 7.21) | **20.3** (7.08; 2.55; 6.50) |
| 4 (13) | **22.1** (7.83; 3.13; 6.80) | 22.8 (7.93; 3.16; 7.25) | **22.7** (7.86; 3.13; 6.95) |
| written, tok/s | **97.99** | 93.53 | **95.99** |
| read, tok/s | 915.15 | 915.30 | 901.84 |

| positions (passes) | full context's load, a later job: main | this build | main |
|---|---|---|---|
| 1 (256) | 12.0 (5.71; 1.72; 2.23) | **11.9** (5.69; 1.68; 2.19) | 11.9 (5.71; 1.72; 2.15) |
| 2 (118) | 17.0 (6.31; 2.19; 4.37) | **16.7** (6.28; 2.15; 4.25) | 16.9 (6.31; 2.19; 4.25) |
| 3 (41) | 20.1 (7.13; 2.58; 6.54) | **20.0** (7.09; 2.55; 6.56) | 20.1 (7.13; 2.58; 6.53) |
| 4 (13) | 24.3 (7.95; 3.15; 8.82) | **22.7** (7.93; 3.13; 7.23) | 22.6 (7.96; 3.15; 7.06) |
| written, tok/s | 95.47 | **97.01** | 96.36 |
| read, tok/s | 916.27 | 900.69 | 902.76 |

At the word's load a pass of one position took 0.1 to 0.2 ms less and the reply was written 1.3 to 1.5% faster,
this build in the middle of the job. At the full context's load the two jobs disagree by their places: with
main in the middle, this build wrote 2.6 to 4.8% faster; with this build in the middle, 0.7 to 1.6%, a pass of
one position 0 to 0.1 ms shorter and of two 0.2 to 0.3. The smaller is the one to go by: on the GPU's clock
the layers up to their picks and the experts are 0.02 to 0.04 ms shorter a pass, and the GPU's wait for the
CPU's sums moved with the run.

With the cache warm-up by the CPU's share as the app runs a 4-bit word (`KEYHOLE_WARM=share`, the same command
at the full context's load), main, this build, main in one job: written 102.63, **103.14**, 102.21 tok/s, a
pass of one position 11.1, 11.1, 11.2 ms (4.75, 4.69, 4.75 up to the picks), of three 19.3, 19.0, 19.2, of four
22.1, 21.6, 22.0.

Never waiting (`--no-wait 0`, as the app runs this model), at the word's load, this build, main, this build in
one job (the same command with `--no-wait 0`; each run 28, 119, 140 and 109 passes of one to four positions):
written 102.01, 100.46 and 99.42 tok/s (the third run read at 1,000.80 tok/s where the others read at 1,027);
a pass of one position 10.5, 10.8 and 10.6 ms (5.78, 5.83, 5.78 up to the picks; 1.88, 1.93, 1.87 the
experts; 0.70, 0.92, 0.76 idle), of four 17.3, 17.6 and 18.0.

## The gates

On this build's engine (`62683fa`), each recorded hash (`gates.sh` and `gatecheck.py` of the study's scratch
folder): Qwen4-35B-A3B's 4-bit-experts file `7b1ae35bde8da98a` a token at a time and with `--batch 46`, with
experts moving `8186ed5c33755dce` twice; its 8-bit file `c01cb1a95f03ab1d` a token at a time, with `--batch 4`
and `--batch 46`, its head's cache `eed15236e4922751` filled by the chains and in runs of 8, the GPU's ten best
the CPU's at 282 of 282 draft steps, the written reply `46df262d3e0cafc5`; UD-IQ4_XS `ccedd55e2892fec9`;
UD-Q5_K_M `bca5f6ec7b18dfa3`; UD-Q4_K_M with experts moving `1473da52e9df4fdb` twice; Flash-Next
`f6619eb5c28cdb77` a token at a time and with `--batch 46`; every pick the lab's in each `verify`. `cargo test`:
174 passed, every line "0 failed". Not run: UD-Q4_K_M a token at a time and its long pieces, UD-Q4_K_XL,
UD-Q5_K_XL, UD-Q6_K_XL, the budget of 8, Flash-Next with experts moving and `back`, `KEYHOLE_LATE=0`, the
tokenizer and chat format (untouched).

## Priced again, not built

- **The CPU finding a step's picks from the router's logits**, the GPU's picks behind them: the logits and
  every h′ would have to be in RAM before the picks, so a second event a layer the CPU waits for, and every h′
  over the link. By the forms above such an event costs the CPU 3 to 3.5 us of the card's cache written back
  (cached memory) or the writing kernel 2 to 5 us (uncached), against the picks' 4.6 us it would take off the
  CPU's way.
- **The router's product and its picks in one dispatch**: some 1 to 2 us a layer; the picks take a workgroup
  of 256 threads, which the product's are not, and the last workgroup must see every other's sums.

## The barrier to the CPU for the hand-off's buffer alone

A buffer's barrier (`VkBufferMemoryBarrier` on the hand-off's memory) in place of the event's barrier for all
memory, measured and not kept: the CPU saw its picks as soon as with the copies (the way there 1.1 to 1.5 us),
but the GPU's experts took 2 to 2.5 us a layer longer (51.8 and 48.4 against 49.4 and 46.2 at the word's
load), as if the card waited for its cache's write-back before going on. At the word's load, A B A in one job:
116.04 and 116.08 tok/s written against 116.84, a pass of one position 10.3 ms against 10.2. At a full
context's load, the buffer's barrier first: 96.55 against 95.74, a pass of one position 11.9 against 12.0, of
two 16.8 against 17.2, the first place of a job. The same for the join's wait (a buffer's barrier on cpu_in
for the next layer's first kernel, all memory for the copies) at a full context's load: 95.45 against 95.74,
third against second. Neither was kept: what one load gains the other loses, inside the spread of a job's
places.

## Not done, not checked

- One job at the word's load against main and two at the full context's, whose places in the job moved the
  written speed by more than the build did.
- The comparisons of the forms and of `KEYHOLE_JOIN=0` are one job each, the form being compared not always
  in the same place; at the full context's load `KEYHOLE_JOIN=0` ran third.
- The forms were not timed without `KEYHOLE_TIMES`, whose stamps sit between the kernels and the barriers.
- Never waiting (`--no-wait 0`, as the app runs this model) was timed in one job at the word's load only
  (above), and no gate runs it; its picks take the same kernel.
- A card without VRAM the CPU writes, or a load whose rows are lent (`block`), keeps the join's copy; not
  timed.
- Flash-Next's speed was not timed (its gates ran).
- Why the CPU's experts took less time at the full context's load with the sum written into VRAM.

# The twenty-first pass: weights read into the card's cache beside the kernels that wait, and a layer's mixer and the rest in one compute pass

Qwen4-35B-A3B's 4-bit-experts file with its head as the app serves it, as in the passes before. The question:
what is left of a written pass's layers up to their picks above the time their bytes take, and what of it goes
with every bit kept. On main (`13057a4`) a pass of one position spent 5.74 and 5.75 ms there on the GPU's clock
(the like-for-like command, below), for some 3.6 ms of bytes at 540 GB/s. Two changes are kept, neither of which
changes a kernel's arithmetic; six more were measured and are not kept. No control was run.

**In short:**
- **Where the time above the bytes is** (`kbench kinds 10300`, ms of a step's 40 layers in the step against their
  bytes at 540 GB/s): the delta rule 0.562 (0.233), the four mixer products 0.933 (0.66), the indexer's five kernels
  0.333 (0.073), the attention's scores, classes and join 0.402, the router's product 0.272 (0.078) and its picks
  0.189, the two write-backs 0.207 (0.023), the linear layers' output product 0.590 (0.495). The large products run
  near the memory's rate (the linear layers' input 1.519 for 1.493).
- **A small product read cold waits on the memory.** Alone, its runs one after another, so that its weights were in
  the card's 64 MB cache from the round before, the router's 40 runs took 0.141 ms and the indexer's q and k
  projections' 10 runs 0.059; in the step, where every layer's weights come cold from VRAM, 0.272 and 0.154.
- **Built: weights read into the cache beside a kernel that waits** (`k::fetch`, qwen4.rs `fetches`;
  `KEYHOLE_FETCH=0`: none, as before). A kernel of 16 workgroups reads a buffer's words and writes nothing that a
  kernel reads. Dispatched right after a kernel that waits more than it reads, with a sink of its own, so that
  wgpu puts no barrier before it, it runs beside that kernel, and a product a few kernels on finds its weights in
  the cache. Five, by the trials below: the router's weights (1 MB) beside the write-back after the token mixer, in
  every layer; in the attention layers the indexer's projections (2.5 MiB) beside the attention mixer's down
  product, the attention's output product's first 2 MiB beside the indexer's choice and its next 4 MiB beside the
  attention by class; in the linear layers their output product's first 4 MiB beside the delta rule. A step and a
  short run have them; a prompt's pieces, whose products read each weight for many positions, do not.
- **Built: a layer's mixer and the rest up to its picks in one compute pass**, where the layer has the picks'
  hand-off and records nothing (encode.rs `one_pass`; `KEYHOLE_ONE_PASS=0`: two, as before). A dispatch in a pass
  of its own costs 4.06 us where one after another in a pass costs 1.13 (`kbench gaps`).
- **kbench** (`engine 10300 N 15`, ms up to the picks, as before and as built in turn, two pairs): a step 5.89 and
  5.87 to 5.64 and 5.64; a run of 2 6.63 and 6.62 to 6.40 and 6.40; of 3 7.74 and 7.75 to 7.54 and 7.54; of 4
  7.89 and 7.89 to 7.67 and 7.66. The shared and VRAM experts as they were (1.89 to 1.89 and 1.90).
- **The engine** (main and this build, the same tokens in the same passes): at the word's load a pass of one
  position's layers up to their picks took 5.74 and 5.75 ms to 5.44 and 5.45, of two 6.35 and 6.36 to 6.09, of
  three 7.28 and 7.29 to 7.06 and 7.07, of four 8.17 and 8.23 to 7.85; written 117.29 and 117.69 to 122.18 and
  119.89 tok/s. At a full context's load the layers up to their picks took 4.45 to 4.51 to 4.28 to 4.30 a pass of
  one position, and the written speed went with the place in the job: the CPU's experts set the pass there.
- **Not kept** (`docs/negative-results.md`): fetches of more bytes or with more workgroups; fetches of the mixers'
  products, the shared expert and the delta rule's state; the next layer's mixer read beside the VRAM experts; the
  shared expert's products beside the VRAM experts' with no barrier between them; the indexer's product before the
  attention's.

## How it was measured

kbench at Qwen4-35B-A3B's shapes with the engine's four copies of the recurrent state, at position 10,300; each
comparison in turn in one rig job. kbench builds a step as the engine has it, the fetches and the one pass
included (`KEYHOLE_FETCH=0 KEYHOLE_ONE_PASS=0`: as before); `KBENCH_FETCH` puts other fetches in their places for
the trials.

```
K=engine/target/release/kbench.exe
KBENCH_MODEL=35b KBENCH_COPIES=4 [KEYHOLE_FETCH=0] [KEYHOLE_ONE_PASS=0] $K engine 10300 N 15   # a run of N as qwen4.rs submits it
KBENCH_MODEL=35b KBENCH_COPIES=4 KBENCH_FETCH=PLACE:MIB[@W],... [KBENCH_FETCH_GROUPS=G] $K engine 10300 1 15
#   PLACE: the kernel a fetch goes beside (wb the write-back after the token mixer, md the attention mixer's down
#   product, delta, conv, sel the indexer's choice, sco the attention's scores, cls the attention by class, rt the
#   router, vx the VRAM experts' gate and up, which reads the next layer's mixer); W: which weights (model.rs `fetched`)
KBENCH_MODEL=35b KBENCH_COPIES=4 KBENCH_VRAM_ORDER=1|2|3 $K engine 10300 N 15   # the shared expert beside the VRAM experts
KBENCH_MODEL=35b KBENCH_COPIES=4 KBENCH_IDX_FIRST=1 $K engine 10300 1 15        # the indexer's product before the attention's
KBENCH_MODEL=35b KBENCH_COPIES=4 $K kinds 10300 ; $K gaps
```

The engine: the round's like-for-like command (`run` of the 4-bit-experts file with its head's 4-bit copy, 16 GB of
RAM, `KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1
KEYHOLE_WARM=share`, following the kept drawn reply of 600 tokens to the 10,000-token session-like prompt with
`--follow`; at a full context's load also `KEYHOLE_KV16=1 --ctx 262144 --vram-gb 3.361`), main `13057a4` and this
build from one folder, in turn in one rig job. Every run printed, against the kept run, the same most likely token
at 599 of 599 positions and KL 0.00e0.

## The fetches

Read cold, a product of a megabyte or two spends more on its first loads than on its bytes; read beside a kernel
that waits (the write-backs, the indexer's choice, the attention's classes, the delta rule's walks), the bytes come
while the memory would idle. Each fetch must end before the kernel beside it does: the barrier before the next kernel
waits for all that runs.

`kbench engine 10300 1 15`, ms of a step's layers up to their picks and of its shared and VRAM experts; the lines
of a block are one job, in turn, 16 workgroups a fetch unless the line says otherwise:

| fetches beside the kernels that wait | up to the picks | shared and VRAM experts |
|---|---|---|
| none (two passes a layer) | 5.87, 5.87 | 1.89 |
| the linear layers' output product, 4 MiB beside the delta rule, 48 workgroups | 5.95, 5.93 | 1.90 |
| the same, 6 MiB | 5.94, 5.93 | 1.90 |
| 4 beside the delta rule, 3 beside the indexer's choice, 4 beside the attention's scores, 6 beside the classes, 48 workgroups | 6.01, 6.00 | 1.90 |
| none | 5.88, 5.88 | 1.89 |
| 2 MiB beside the delta rule, 48 workgroups; 16 | 5.92, 5.94; 5.88, 5.88 | 1.89 |
| 4 MiB beside the delta rule | 5.84, 5.85 | 1.90 |
| 2 MiB beside the indexer's choice | 5.82, 5.84 | 1.88, 1.89 |
| 3 MiB beside the attention's classes | 5.83, 5.84 | 1.89 |
| none | 5.88, 5.86 | 1.89 |
| the router's 1 MB beside the delta rule and the attention's classes | 5.79, 5.79 | 1.88 |
| the router's beside the write-back after the token mixer (kept) | 5.79, 5.78 | 1.88 |
| hc_ffn_down's, hc_ffn_up's and the router's (5.5 MiB) beside the delta rule and the classes | 5.97, 5.94 | 1.88, 1.87 |
| none | 5.89, 5.85 | 1.90, 1.88 |
| the router's beside the write-back | 5.81, 5.80 | 1.89 |
| and the indexer's projections beside the attention mixer's down product (kept) | 5.77, 5.76 | 1.89 |
| and instead beside the mixer's up product | 5.76, 5.76 | 1.89 |
| and the next layer's hc_attn_down (2.2 MiB) beside the VRAM experts' gate and up | 5.74, 5.73 | 2.01, 2.01 |
| and its hc_attn_up too (4.4 MiB) | 5.60, 5.60 | 2.18, 2.18 |
| the router's and the indexer's, one pass a layer (the first engine build) | 5.72, 5.73 | 1.88 |
| and 4 MiB of the output product beside the delta rule | 5.69, 5.71 | 1.89 |
| and 4 beside the attention's classes | 5.68, 5.69 | 1.88 |
| and 2 beside the indexer's choice, 4 beside the classes | 5.66, 5.65 | 1.88, 1.89 |
| and 4 beside the delta rule, 2 beside the choice, 4 beside the classes (kept) | 5.62, 5.62 | 1.89 |
| the router's and the indexer's, and 1 MiB beside the convolution | 5.71, 5.73 | 1.88, 1.89 |
| none (two passes) | 5.88, 5.89 | 1.89 |

- **More bytes, or more workgroups, cost more than the cache gives back.** A fetch of 48 workgroups beside the delta
  rule slowed the step where one of 16 sped it; the router's 2, 3 and 5.5 MiB beside the write-back (taking the
  shared expert's first bytes with it) took the layers up to their picks to 5.80, 5.88 and 5.97 ms for 5.75 with
  the router's alone, the shared expert's products 0.05 to 0.10 ms shorter. The shared expert's gate and up, 2 or 4.4
  MiB beside the delta rule and the classes: 5.85 and 5.94 for 5.75, the experts 1.78 and 1.80 for 1.88.
- **The next layer's mixer beside the VRAM experts** moved the time from one column to the other: 0.07 and 0.21 ms
  off the layers up to their picks, 0.12 and 0.29 onto the experts. In the engine a layer whose CPU part outlasts the
  GPU's experts would hide them, but the commands are made before the picks say which layers those are; the cache
  warm-up reads in that wait and stops when the CPU is done (`KEYHOLE_WARM`).
- **The delta rule's state** (2 MiB, the copy a step reads) beside the convolution: 5.74 and 5.73 for 5.73 and 5.71
  without it. What the delta rule waits for is its walks, not its state's reads (the nineteenth pass).
- **Flash-Next's shapes**, a step: 9.93 and 9.94 ms as before; the router's and the indexer's fetches with one pass
  9.94 and 9.94; all five 9.86 and 9.86. Its router (2.6 MB) and indexer (3.3 MB) are larger, and gain nothing.

## One pass a layer

`kbench engine 10300 1 15`, ms up to the picks, the mixer and the rest in two passes and in one, in turn, three
pairs in one job: 5.85, 5.86, 5.88 against 5.84, 5.84, 5.84; with the router's and the indexer's fetches 5.75,
5.78, 5.77 against 5.73, 5.73, 5.75. In the engine, `KEYHOLE_ONE_PASS=0` on this build took a pass of one position's
layers up to their picks to 5.49 ms for 5.44 and 5.45 (the job below).

## The shared expert beside the VRAM experts, and the indexer's product first

- **The shared expert's gate and up beside the VRAM experts' with no barrier between them** (`KBENCH_VRAM_ORDER`):
  a step's shared and VRAM experts 1.93 to 2.04 ms for 1.89, a run of 3's 2.60 to 2.67 for 2.54, whichever came
  first and wherever the shared expert's down went. Both read at the memory's rate, and side by side they share it.
- **The indexer's q and k product before the attention's, with no barrier between them** (`KBENCH_IDX_FIRST=1`),
  so that it runs beside the large product rather than after its last workgroups: 5.85 and 5.87 ms for 5.88 and
  5.86. Nothing, as after it (the nineteenth pass).

## The engine

At the word's load (5,457 experts in VRAM), main and this build in turn, two jobs; ms a pass by the positions its
checking run had (on the GPU's clock: the layers up to their picks; their shared and VRAM experts; the GPU idle
until the CPU's sums):

| positions (passes) | main | this build | main | this build |
|---|---|---|---|---|
| 1 (224) | 10.8 (5.75; 1.88; 1.07) | **10.3** (5.45; 1.89; 0.91) | 10.8 (5.74; 1.88; 1.03) | **10.5** (5.44; 1.89; 1.05) |
| 2 (128) | 14.0 (6.35; 2.55; 1.59) | **13.3** (6.09; 2.56; 1.31) | 14.0 (6.36; 2.56; 1.63) | **13.7** (6.09; 2.55; 1.62) |
| 3 (41) | 17.6 (7.29; 3.18; 1.76) | **16.9** (7.07; 3.17; 1.41) | 17.4 (7.28; 3.18; 1.88) | 17.6 (7.06; 3.17; 2.18) |
| 4 (9) | 18.5 (8.23; 3.76; 2.18) | 18.5 (7.85; 3.73; 2.26) | 18.3 (8.17; 3.76; 1.91) | **18.1** (7.85; 3.73; 2.22) |
| written, tok/s | 117.29 | **122.18** | 117.69 | **119.89** |
| read, tok/s | 989.17 | 992.17 | 1,026.15 | 1,027.62 |

In an earlier job the first build of this pass (the router's and the indexer's fetches and the one pass, without
the output product's) took a pass of one position's layers up to their picks from 5.75 and 5.74 ms to 5.60 and 5.60,
written 121.24 and 119.83 tok/s to 122.23 and 122.12. Each change alone, this build in one job (all on, then
`KEYHOLE_FETCH=0`, then `KEYHOLE_ONE_PASS=0`, then all on): up to the picks 5.45, 5.69, 5.49, 5.44 ms a pass of one
position; written 120.93, 120.86, 119.79, 122.11 tok/s. Of the 0.30 ms a pass of one position's layers lost, the GPU
waited longer for the CPU's sums in some runs: the CPU's experts that RAM holds took 1.07 to 1.17 ms a pass there.

At a full context's load (`KEYHOLE_KV16=1 --ctx 262144 --vram-gb 3.361`: 1,899 experts in VRAM), two jobs, this
build first in one and main first in the other:

| positions (passes) | this build | main | this build | main | this build | main |
|---|---|---|---|---|---|---|
| 1 (193) | 12.0 (4.30; 1.63; 3.51) | 11.6 (4.51; 1.63; 2.94) | 11.5 (4.29; 1.63; 3.12) | 12.0 (4.45; 1.63; 3.34) | 11.6 (4.28; 1.63; 3.16) | 12.1 (4.45; 1.63; 3.47) |
| 2 (163) | 16.9 (4.64; 2.05; 6.38) | 16.0 (4.75; 2.05; 5.39) | 16.4 (4.64; 2.05; 5.92) | 16.5 (4.73; 2.05; 5.86) | 16.7 (4.63; 2.05; 5.87) | 17.5 (4.74; 2.05; 6.82) |
| 3 (32) | 20.3 (5.55; 2.47; 8.25) | 20.2 (5.58; 2.50; 8.03) | 20.4 (5.55; 2.48; 8.26) | 21.1 (5.56; 2.50; 8.78) | 21.4 (5.54; 2.47; 8.73) | 20.8 (5.60; 2.50; 8.41) |
| written, tok/s | 102.50 | 107.03 | 105.58 | 103.43 | 103.86 | 100.17 |

There the cache warm-up already reads the next layer's weights while the GPU waits for the CPU's sums, and the
layers up to their picks lose 0.15 to 0.23 ms a pass of one position, 0.09 to 0.12 of two, 0.01 to 0.06 of three, and nothing of four (5 passes). The GPU
waits 2.9 to 3.5 ms a pass of one position for the CPU's experts (28.5 to 30.7 us an expert of RAM's, 12 to 23 us a
call, from run to run), and the written speed went with the run's place: the run in the middle of each job wrote
the fastest, main's in one and this build's in the other (this build 102.50, 105.58 and 103.86 tok/s, main 107.03,
103.43 and 100.17).

## The gates

On this build's engine (`6ed81ba`), each recorded hash with every pick the lab's: Qwen4-35B-A3B's 8-bit file
`c01cb1a95f03ab1d` a token at a time, with `--batch 4` and `--batch 46`, with experts moving `29eeef05169b0f04`, the
budget of 8 `ab9d8fa397960c8b`, the reply `46df262d3e0cafc5`, its head's cache `eed15236e4922751` filled by the
chains and in runs of 8 (the GPU's ten best the CPU's at 282 of 282 draft steps); the 4-bit-experts file
`7b1ae35bde8da98a` a token at a time and with `--batch 46`, with experts moving `8186ed5c33755dce` twice,
`KEYHOLE_LATE=0` `ff090eeae4de6577`, `--batch 46 --trades 0` `401d9f82e94733f6`; UD-IQ4_XS `ccedd55e2892fec9` (also
`--batch 46`), by expert `891f4e9347a00485`; UD-Q5_K_M `bca5f6ec7b18dfa3`; UD-Q4_K_M `60a33d67c58763ac` (also
`--batch 46`), with experts moving `1473da52e9df4fdb` twice, `KEYHOLE_LATE=0` `21dc5e3f7572de96`, by expert
`df8e07a8ebf5956c`; UD-Q4_K_XL `381635b3faf68f69` (also `--batch 46`), by expert `c09200d20c5c058d`; UD-Q5_K_XL
`5cf04e8ebdc5db2d` (also `--batch 46`); UD-Q6_K_XL `0327825f23a1ce3d`; Flash-Next `f6619eb5c28cdb77` a token at a
time and with `--batch 46`, with experts moving `17824bbef4fa73ec`, `--batch 46 --trades 0` `af0aea7703ac6ea4`, the
budget of 8 `0887f49479e0968f`, `back` `2ccb92608d152a86`. `cargo test`: 175 passed, every line "0 failed".
`kbench rewrites`: the same bits.

## Not done, not checked (the twenty-first pass)

- The fetches' places and sizes were chosen by kbench at one position (10,300) and the 4-bit-experts file's shapes;
  the 8-bit file, unsloth's files and Flash-Next take the same fetches, and their speed was not timed (their gates
  ran). The head's draft step has none.
- A checking run in halves (`KEYHOLE_HALVES`) takes the fetches in both halves, each half's on the same sink; not
  timed.
- A served session, and never waiting (`--no-wait 0`), were not run on this build.
- Whether a fetch's bytes stay in the card's cache or in its L2 was not looked at; only the products' times were.

# The twenty-second pass: a short run's experts with its positions together, and unsloth's short rows by eight threads

Qwen4-35B-A3B with its head as the app runs it, on the file the app offers first (unsloth's UD-IQ4_XS) and on the
4-bit-experts file. With the head of 2026-12-07 most passes check four positions (557 of 898 on the code prompt), so the
question was the one of the passes before at one position and in runs of two to four: what of a written pass's layers on
the GPU is above the time their bytes take, and what of it goes with every bit kept. Two changes are kept, neither of
which changes a kernel's arithmetic; six more were measured and are not kept. Then, with up to 8 drafts a pass, runs of
five to eight positions were made to cost a position what shorter runs cost, and a run's recurrent state was held in two
copies, a refused draft's kept positions walked again. No control was run.

**In short:**
- **A short run's VRAM experts read an expert again for every position that picked it.** On the warm-up's routing of
  consecutive tokens (UD-IQ4_XS's experts, each run's read cold), a run of four has 32 pairs of a position and an expert a
  layer for 17.3 experts. Its gate and up took 62.6 us a layer and its down 36.6, where computing only each expert's first
  pair (wrong numbers) took 49.8 and 24.9 (`kbench kqruns`).
- **Built: a short run's gate and up with the run's positions together in the grid** (`k::together`,
  kquant_kernels::experts_in_together; `KEYHOLE_TOGETHER=0`: as before). The kernels' workgroups are taken (pick, position,
  rows) where they were (rows, pick, position), so that a block of rows' workgroups of every position and pick start
  together and positions that picked one expert ask for its rows at about the same time. Each workgroup computes what it
  computed. A run of four's gate and up 62.6 to 50.7 us a layer, of three 51.5 to 41.6, of two 39.5 to 34.4; a step's
  as before. Every file takes it: the K-quant kernels and the IQ4_NL and Q8_0 ones.
- **Built: a K-quant product of rows of fewer than 32 units by eight threads a row** (kquant_kernels::narrow_rows,
  `step_as`; `KEYHOLE_NARROW=0`: as before). UD-IQ4_XS's hc_attn_up and hc_ffn_up are Q6_K rows of 256 weights, eight
  units: PRODUCT's 32 threads a row left 24 idle in a step, and a short run's 4x4 shape 28 of 32 (`engine timing`: 218 GB/s
  in a step). By eight threads a row, a position a workgroup, a matrix took 6.49 to 5.18 us in a step, 10.96 to 7.12 in a
  run of four and 21.24 to 10.92 in a run of eight (`kbench kqnarrow`), every word the step kernel's.
- **The engine** (UD-IQ4_XS as the app starts it, the code prompt, 3,000 tokens of the most likely token with the head,
  both changes off and on in turn, two jobs): written 210.69, 209.50, 211.42 and 210.35 tok/s off, 218.09, 219.34, 220.06
  and 218.34 on, each pair writing the same tokens: 3.9 to 4.1% more. A pass of four positions on the GPU's clock: the layers
  up to their picks 7.84 to 7.88 ms to 7.61 to 7.62, the shared and VRAM experts 4.51 to 4.53 to 4.14; the pass 16.4 to
  16.6 ms to 15.8 to 15.9. On the 4-bit-experts file (the first change alone) a pass of four's experts 3.80 to 3.60 ms.
- **Not kept** (`docs/negative-results.md`): each expert a run picked read once by kernels that scan the run's picks
  (slower: a run of four's gate and up 77.4 us for 62.3); down with the positions together (nothing); down asking for all
  its picks at once (slower); the shared expert's gate and up before the picks (kbench: 0.07 to 0.11 ms off the GPU's
  part, the picks 0.15 ms later); a run of four's commands made ahead (`KEYHOLE_MADE_RUNS=4`: 211.60 and 212.93 tok/s for
  213.72 and 213.86); a short run's Q4_K down by eight threads a row (kbench 36.7 to 29.4 us a run of four, the engine's
  experts as they were).
- **Built: runs of 5 to 8 positions on the delta rule's relay, and K-quant runs of 5 and 6 in shapes of their own**
  (`KEYHOLE_RELAY_SHORT=0`, `KEYHOLE_FIVE_SIX=0`: as before). A run of five positions took 1 ms more than a run of four
  up to its picks, where a position of runs of two to four took 0.6 to 0.9: its delta rule took k::delta_runs and its
  attn_qkv_gate (Q5_K) the kernel of 8 positions. With `--draft 8`: the layers up to their picks a pass of five 8.37 to
  7.97 ms, of eight 9.96 to 9.47; written 199.36 and 201.65 tok/s to 202.45 and 202.31.
- **Built: a run's recurrent state in one copy, a refused draft's kept positions walked again, and the state in two
  copies** (k::delta_relay_once, k::delta_replay, qwen4/replay.rs; `KEYHOLE_REPLAY=0`: a copy a position, as before). With
  `--draft 8` the state was held in eight copies, 63 MB each; now two, and the experts take the rest: 6,297 experts in
  VRAM to 6,512 at the word's load, written 203.46 tok/s to 206.64; at a full context's load 127.29 to 133.48.

## How it was measured

kbench on the model's own files where the kernels are unsloth's (`kqruns`, `kqnarrow`, new), and at Qwen4-35B-A3B's shapes
with the engine's four copies of the recurrent state where they are the 4-bit-experts file's (`engine 10300 N 15`); each
comparison in turn in one rig job.

```
K=engine/target/release/kbench.exe
MUX=models/Qwen4-35B-A3B-UD-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
$K kqruns $MUX $C4/warm-wiki-1200.bin 16 9      # layers 16 to 23's experts, 64 runs of consecutive tokens a length, read cold
$K kqnarrow $MUX 9                               # the file's K-quant products of rows of fewer than 32 units
KBENCH_MODEL=35b KBENCH_COPIES=1|4 $K engine 10300 4|2 15
KBENCH_MODEL=35b KBENCH_COPIES=4 KBENCH_SHARED=early $K engine 10300 1|4 15
$E timing $MUX $C4/warm-wiki-300.bin --at 3000 --vram-gb 9          # each kind of kernel alone, a step and (--batch 4) a run
```

The engine: `run` of UD-IQ4_XS as the app starts it (`KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=0.6 KEYHOLE_BAR=0
KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share`, `--ctx 32768 --ram-gb 16 --head` the head's
4-bit copy, the warm-up of 1,200 tokens), the code prompt (`engine/fixtures/qwen-code-prompt.bin`), 3,000 tokens of the
most likely token, one executable with the switches off and on in turn. Every pair compared wrote the same tokens: the
text follows which experts VRAM holds at a near tie (`results/qwen.md`, "A hot set of another size moves a pick"), and in
one job two of the four runs wrote another text than the other two, so there each run is compared with the run of the
other setting that wrote its text.

## A short run's VRAM experts on real routing

`kbench kqruns`: the experts of layers 16 to 23 in VRAM, a run's window in each layer in turn, so that a window's experts
were last read some 200 MB of other experts before, as in a pass; the picks of consecutive tokens of the warm-up at each
layer. us a layer on the GPU's clock (the median of 9 rounds); "each expert once" computes only each expert's first pair
(wrong numbers, the bound of reading each expert once); "at random" the first position's picks and the others' at random
(few repeats):

| run | pairs (experts) a layer | as built: gate and up, down | positions together | each expert once | at random |
|---|---|---|---|---|---|
| 1 | 8 (8) | 24.6, 11.6 | 24.6, 11.6 | | |
| 2 | 16 (11.8) | 39.5, 19.2 | **34.4**, 19.2 | 35.7, 15.6 | 44.1, 21.2 |
| 3 | 24 (14.8) | 51.5, 28.0 | **41.6**, 28.3 | 43.6, 20.4 | 59.9, 31.1 |
| 4 | 32 (17.3) | 62.6, 36.6 | **50.7**, 37.3 | 49.8, 24.9 | 75.0, 39.3 |

Gate and up as built read an expert's rows once a position: a block of rows' workgroups of a position's eight picks, then
the next position's, so that a second position's reads of an expert come some 4,000 workgroups after the first's. With the
positions together the second reads come with the first and the card serves them once. As built a repeated pair already
cost less than a new expert (62.6 us for 17.3 experts and 14.7 repeats, against 75.0 for 30.4 experts at random); together
the repeats cost next to nothing (50.7 against the bound's 49.8). Down does
not gain (36.6 to 37.3): its workgroups, which take two rows of every pick of a position, do not wait on the expert's
bytes. With every expert's rows read from the card's cache (the same layer's windows one after another, an earlier job),
a run of four's gate and up took 37.4 as built and 35.5 together: the gain is in the reads from VRAM.

**Bits.** kqruns compares every word of every window's sums by the two grids (`the same bits` for runs of 1 to 4); the
engine's gates below with runs of 2, 3, 4 and 8.

## A K-quant product of short rows by eight threads a row

`engine timing` of UD-IQ4_XS (a step at position 3,000, each kind of kernel alone): the Q6_K products of 8,192 rows of 256
weights (hc_attn_up and hc_ffn_up, 80 a pass) at 218 GB/s, 0.63 ms a step for 0.26 of bytes at 540 GB/s; the Q5_K linear
layers' input at 453 GB/s, the output matrix at 501. `kbench kqnarrow`, the file's hc_attn_up of layer 0 in copies filling
256 MB (read cold), us a matrix, the median of 9 rounds, every form every word of the step kernel's at every position:

| run | as built | 8 threads a row x 1 row | x 2 | x 4 | 4 threads x 1 | x 2 |
|---|---|---|---|---|---|---|
| 1 | 6.52 (1x1) | **5.19** | 5.59 | 5.89 | 5.65 | 5.82 |
| 2 | 10.92 (1x1) | **5.70** | 6.39 | 6.69 | 6.39 | 6.56 |
| 3 | 10.97 (4x4) | **6.60** | 7.39 | 7.42 | 7.46 | 7.46 |
| 4 | 10.98 (4x4) | **7.13** | 8.16 | 7.91 | 8.27 | 7.38 |
| 6 | 21.13 (4x8) | **8.76** | 9.27 | 9.36 | 9.48 | 9.26 |
| 8 | 21.24 (4x8) | **10.92** | 11.11 | 12.04 | 11.46 | 11.73 |

(2 and 1 threads a row were slower still.) `step_as` lays a row's 32 thread-sums on eight threads, four each, the sums past
the row's units 0.0, and halves them in workgroup memory as 32 threads would: product's bits whatever the shape
(kquant_kernels.rs, `Shape`). The engine takes eight threads a row, one row a group, for a step and for runs of up to 8;
a prompt's pieces keep the batch's shape. UD-Q4_K_M and UD-Q5_K_M hold these matrices in Q8_0 and do not take this
change (the XL files' were not looked at).

In the engine (both with the first change, the second off and on in turn, one job, the same tokens): the layers up to their
picks 5.34 and 5.35 ms to 5.22 and 5.22 a pass of one position, 6.25 and 6.26 to 5.90 and 5.91 of two, 7.12 and 7.14 to
6.82 and 6.83 of three, 7.84 and 7.86 to 7.59 and 7.60 of four; written 216.99 and 216.72 tok/s off, 219.99 and 218.65
on.

## The positions together in the engine

The first change alone, off and on in turn in one job a file, the same tokens; ms a pass on the GPU's clock (up to the
picks; the shared and VRAM experts; the GPU idle until the CPU's sums):

| file, positions | off | on | off | on |
|---|---|---|---|---|
| UD-IQ4_XS, 2 | 6.21; 2.88; 0.68 | 6.23; **2.74**; 0.75 | 6.23; 2.89; 0.72 | 6.23; **2.74**; 0.84 |
| UD-IQ4_XS, 3 | 7.09; 3.67; 0.64 | 7.12; **3.36**; 0.69 | 7.08; 3.67; 0.67 | 7.10; **3.36**; 0.76 |
| UD-IQ4_XS, 4 | 7.79; 4.51; 0.42 | 7.83; **4.15**; 0.45 | 7.81; 4.51; 0.52 | 7.81; **4.15**; 0.59 |
| UD-IQ4_XS, written tok/s | 214.40 | 217.35 | 211.87 | 212.69 |
| 4-bit experts, 3 | 6.66; 3.11; 1.05 | 6.67; **2.97**; 1.21 | 6.65; 3.10; 1.35 | 6.67; **2.97**; 1.45 |
| 4-bit experts, 4 | 7.44; 3.80; 1.18 | 7.46; **3.60**; 1.30 | 7.44; 3.80; 1.50 | 7.44; **3.59**; 1.55 |
| 4-bit experts, written tok/s | 280.65 | 281.80 | 272.97 | 276.57 |

The experts' part of a pass of four is 0.36 ms shorter on UD-IQ4_XS and 0.20 on the 4-bit-experts file, whose IQ4_NL gate and
up already asked for a thread's whole walk at once; some of it goes to the wait for the CPU's sums, longest on the
4-bit-experts file, where with this head 289 of 588 passes check five to eight positions (5.10 tokens a pass).

## Not kept

- **Each expert a run picked read once, by kernels that scan the run's picks.** Gate and up: the workgroup whose expert an
  earlier position picked does nothing, the others compute the expert for every later position that picked it, the
  weights asked for once and each position's fused multiply-adds in its own chain. Down: the first workgroup of a block of
  rows takes every position, the run's experts listed in workgroup memory and dealt to its quarters, each position's sum
  over its picks in their order at the end. Every word the same (kqruns). A run of four: gate and up 77.4 us for 62.3,
  down 62.5 (a row a workgroup) and 89.6 (two) for 34.4; a step: gate and up 36.3 for 24.6. With the scan one pick at a
  time down took 225 to 255; with scalar loads and no barriers gate and up took 84.5. The gate and up kernel's
  workgroups take one row each and live some 2 us, and the scan's loads and barriers lengthened every one of them more
  than the reads they saved. Taken out; the positions together come to the bound with no scan.
- **Down with the positions together**: above.
- **Down asking for all its picks' weights before it uses any** (`experts_out` with the guard on a pick past the
  position's n taken off, that pick reading pick n - 1's weights, its loops to four picks a half where they went to six):
  the same bits, a step 14.0 us for 11.7, a run of four 39.9 for 36.7.
- **The shared expert's gate and up before the picks** (`KBENCH_SHARED=early`: right after the router's product, with no
  barrier between them; the picks wait for both): a step's layers up to their picks 5.78 and 5.78 ms for 5.63 and 5.64, its
  shared and VRAM experts 1.69 and 1.69 for 1.91 and 1.92; a run of four 7.83 for 7.67 and 2.14 for 2.41. The GPU's part of
  a pass 0.07 to 0.11 ms shorter and the CPU's picks some 0.15 ms later, which the layers where the CPU computes three
  experts or more pay again as a wait. Not built in the engine.
- **A run of four's commands made ahead** (`KEYHOLE_MADE_RUNS=4` against 3, the engine as above, one job): a pass of four's
  layers up to their picks 7.52 and 7.53 ms for 7.81 and 7.83 (the five later submissions' gaps gone), but the GPU idle
  until the CPU's sums 0.69 and 0.62 for 0.44 and 0.45, the run's first submission 0.27 ms after its start for 0.13, the
  pass 16.4 and 16.3 ms for 16.2 and 16.2; written 211.60 and 212.93 tok/s for 213.72 and 213.86.

## Runs of five to eight positions

With `--draft 8` and `KEYHOLE_DEEP=0.9` a pass checks up to eight positions. On the engine's clock (UD-IQ4_XS, the code
prompt, 600 tokens) the layers up to their picks took 7.35 ms a pass of four and 8.37 a pass of five: 1 ms for the fifth
position where each of the second to fourth took 0.6 to 0.9. `engine timing --batch N` (each kind of kernel's time) put the
step from four to five in the delta rule (runs of more than four took k::delta_runs, where runs of up to four take the
relay) and in the K-quant products (attn_qkv_gate in Q5_K, 12,288 rows by 2,048, took the kernel of 4 rows and 8 positions
for runs of five to eight). The relay walks a run four positions at a time and gives DELTA's words at five and eight
positions, one copy and eight (`kbench rewrites delta`). The K-quant products' shapes, us a matrix (`kbench kqshort
MODEL 5 4,5,6,7,8`, the same bits in every shape):

| matrix | run | 4 x 8 (as built) | 4 x 4 | 4 x 5 | 4 x 6 | 2 x 6 |
|---|---|---|---|---|---|---|
| attn_qkv_gate, Q5_K, 12,288 x 2,048 | 4 | 51.2 | **39.7** | 45.9 | 49.8 | 48.3 |
| | 5 | 53.4 | 52.0 | **48.3** | 52.3 | 50.3 |
| | 6 | 53.9 | 53.0 | 61.1 | 53.0 | **51.1** |
| | 7 | 54.5 | 53.5 | 63.4 | 76.5 | 75.8 |
| | 8 | 55.3 | 54.1 | 65.4 | 77.0 | 78.5 |
| output, Q6_K, 248,320 x 2,048 | 5 | 966.0 | 1,116.8 | 937.5 | 1,005.0 | **927.8** |
| | 6 | 979.5 | 1,128.8 | 1,147.1 | 1,011.2 | **958.3** |

So runs of five take 4 x 5 and runs of six 2 x 6 on matrices of 8,192 rows or more (kquant_kernels::run_shape); runs of
seven and eight keep 4 x 8, within 1 us of the best. The engine, one job, off (`KEYHOLE_RELAY_SHORT=0 KEYHOLE_FIVE_SIX=0`),
on, off, on, the same tokens every run, ms a pass up to the picks:

| positions (passes) | off | on | off | on |
|---|---|---|---|---|
| 4 (54) | 7.35 | 7.28 | 7.34 | 7.27 |
| 5 (15) | 8.37 | **7.96** | 8.37 | **7.98** |
| 6 (11) | 8.82 | **8.42** | 8.81 | **8.43** |
| 7 (8) | 9.54 | **9.15** | 9.57 | **9.16** |
| 8 (13) | 9.96 | **9.46** | 9.97 | **9.49** |
| written, tok/s | 199.36 | 202.45 | 201.65 | 202.31 |

The shared and VRAM experts of a pass add 0.64 to 1.2 ms a position past the fourth, where a position of two to four adds
0.6 to 0.7: their kernels are the same at every length, and a deeper pass picks more experts; not looked into further.

## Built: the recurrent state in one copy a run, and in two copies

A run wrote a copy of each linear-attention layer's state for every position it could be taken back to: 2 MB a layer a
position, 63 MB a position. Now (`KEYHOLE_REPLAY=0`: as before) a run reads the copy it starts from and writes the state
of its last position alone, into the other of two copies (k::delta_relay_once), and saves each position's k̂, v, β and
decay as its walk takes them; where a draft is refused, `take_back` calls `replay` (qwen4/replay.rs), which walks the kept
positions again from the copy the run started from, which nothing wrote over, into the other copy (k::delta_replay: the
relay's walk and update on the same values, without its outputs). So the delta rule's state is held in two copies where
it was held in one a position a pass may check, and the load gives the rest of that VRAM to the experts (layout.rs
`beside`). The two copies' ring is the quotient of `Pos.slot` by the ring of the convolution's windows, which keep a copy
a position (three rows each); k::ring moves both. On with the relay for every short run and a checking run in one piece
(`KEYHOLE_HALVES=0`, as the app starts Qwen4-35B-A3B); a run in halves moves the copies on a half at a time and keeps
today's copies.

`kbench rewrites delta`, the state in two copies as the engine holds it: runs of two, three, five and eight positions from
the second copy, the output and the last position's state in the first, the second untouched, then every number of kept
positions walked again into the first: DELTA's words. A drawn text (`--temperature 1 --top-p 0.95 --top-k 20 --seed 1`,
`--draft 8`, 74 drafts refused) was the same with the replay off and on, and with 6,294 and 6,512 experts in VRAM. The
engine, UD-IQ4_XS, `--draft 8` with `KEYHOLE_DEEP=0.9`, 600 tokens of the most likely token, off and on in one job, the same
tokens each pair:

| | off | on |
|---|---|---|
| the word's load, the code prompt: experts in VRAM | 6,297 | **6,512** |
| written, tok/s | 203.46 | **206.64** |
| a pass of four: up to the picks; the GPU idle until the CPU's sums, ms | 7.25; 0.93 | 6.96; 0.92 |
| a pass of eight | 9.47; 1.60 | 9.10; 1.02 |
| a full context's load (`KEYHOLE_KV16=1 --ctx 262144 --vram-gb 3.361`), the chat prompt: experts in VRAM | 1,972 | 1,972 |
| written, tok/s | 127.29 | **133.48** |
| a pass of four: up to the picks; idle, ms | 6.15; 12.99 | 5.95; 12.36 |

The first build (one copy a run, the state still in eight copies) was timed alone too, off, on, off, on: 191.83, 184.00,
186.89, 191.73 tok/s, the layers up to their picks 0.3 ms shorter a pass of three positions or more, and the replay,
about a state's read and write a layer, at the start of the pass after each refused one: no gain inside the spread. The
replay is sent the moment the CPU knows what a pass kept, first in `take_back`. At a full context's load without
`--vram-gb`, 5,297 experts in VRAM off and 5,514 on, but two runs off in two jobs wrote two texts at 5,297 and 5,296
experts, so their speeds (198.76 and 234.05 tok/s off, 279.46 and 283.13 on) are not of one text.

## The gates

On the first pieces' code (`6ac2348`), each recorded hash with every pick the lab's: Flash-Next `f6619eb5c28cdb77` a token at a
time and with `--batch 4`; Qwen4-35B-A3B's 8-bit file `c01cb1a95f03ab1d` a token at a time, with `--batch 4` and `--batch
46`; the 4-bit-experts file `7b1ae35bde8da98a` a token at a time, with `--batch 3`, `--batch 4` and `--batch 46` (5,086
experts in VRAM); UD-IQ4_XS `ccedd55e2892fec9` a token at a time, with `--batch 2`, `--batch 4`, `--batch 8` and `--batch
46` (5,281); UD-Q4_K_M `60a33d67c58763ac` a token at a time and with `--batch 4` (3,909). `cargo test`: 176 passed, every
line "0 failed". `kbench rewrites`: the same bits. Not run: UD-Q5_K_M, the XL files, the budget of 8, experts moving,
`back`, the head's checks (`mtp`), the tokenizer and the chat format (untouched). The later pieces (runs of five to
eight, the state in two copies) were not gated here: `kbench rewrites` printed the same bits.

## Not done, not checked (the twenty-second pass)

- kqruns's routing is the warm-up's (an article of Wikipedia), where a run of four has 19.1 experts a layer on average
  over all layers and 17.3 at layers 16 to 23; the engine's code prompt was not counted.
- The drawn text, a served session, never waiting (`--no-wait 0`) and a full context's load were not timed with either
  change; nor UD-Q4_K_M's, UD-Q5_K_M's and the XL files' speeds, nor Flash-Next's (its gate and up take the first change;
  its gate ran).
- Why down's workgroups do not wait on the experts' bytes was not looked into further than the trials above.
- The narrow shape for a batch's pieces (prompts) was not tried.
- The state in two copies on Flash-Next, in a served session and with the other files; the app's own full context; the
  replay's own time on the GPU's clock.
- Q8_0 products of runs of 5 to 8 positions were left as the ninth pass made them.
- A run of four's commands made ahead (not kept, above): its GPU side is real, the layers up to their picks 0.3 ms
  shorter a pass of four, but the GPU waited 0.2 ms more for the CPU's sums and the run's first submission came 0.14 ms
  later. For it to pay, the remake of a run of four's commands would have to come off the path of the CPU's part, where
  it now delays the first submission and the CPU's experts behind it; that lies between a pass's output and the next
  submission, and was not tried here.
