# What was tried and did not pay

Every idea below was built, measured, replayed or priced, and lost or gained too little to keep.
Each has its number and its record, so that nobody has to try it again blind, and so that whoever
does try it again knows what it has to beat. Each item says how it was judged: "measured" means run
in the engine, "measured in the lab" run in the lab's 32-bit reference, "replayed" counted on
recorded routing without the model, and "priced" worked out by reading the code.

## Index by area

One line an area; every entry is below, in the order listed. Overturned ones are marked.

- [Reading from the drive](#reading-from-the-drive): reading ahead on the next layer's router; one-piece experts; guessing misses from the last token; reading ahead the runners-up; five reads in flight; ordinary stores for the moves' leavers; a deeper line for a short prompt's pieces; counting an expert as held a token late.
- [What RAM and VRAM hold](#what-ram-and-vram-hold): rules for what leaves RAM; the router's scores as worth; a warm-up from the served text; a table of experts picked together; the processor's cache as a tier (priced, then built); leaving out the lightest experts; one benchmark for every question; fewer moves, and 8 moves in exact mode; shared batch buffers.
- [Fewer bits](#fewer-bits): all fixed weights in 4 bits; 3-bit experts in RAM; the output matrix in two steps; GPTQ-style rounding; 8-bit experts beside 4-bit ones; `qwen-lean` as the default; Q4_0 or a table of levels; lossless packing; factored experts.
- [Several tokens a pass](#several-tokens-a-pass): **the drafting head in the default mode (overturned on 2026-11-30: the default mode now takes it)**; a lighter head; drafts copied from the context; more drafts a pass; the head's output over a list as the default; the next layer's mask before B's experts; B computing A's experts first.
- [The mode that never waits](#the-mode-that-never-waits): waiting less than for the heaviest missing pick; other stand-ins; never waiting on Qwen4-35B-A3B; its experts in mapped VRAM; drafts copied from the context.
- [Prompts](#prompts): smaller and larger batches; lent rows in the launchers' modes.
- [Small things on the GPU](#small-things-on-the-gpu): kernel rewrites that kept the bits and did not pay, four on Flash-Next and seven at Qwen4-35B-A3B's shapes.
- [A step's commands and a prompt's trades](#a-steps-commands-and-a-prompts-trades): encoders filled at the load; the next step's commands made early; scratch for the 35B's pieces; the delta rule in registers; a piece that trades nothing.
- [Small things in the server](#small-things-in-the-server): Qwen's own sentence at the thinking cap; temperature 0.6 for code; a scripted history to show the note copied into a call.
- [The machine](#the-machine): heat as why the CPU slows in a sitting; the fabric clock raised.
- [The CPU's kernels](#the-cpus-kernels): a decode by shifts for the AVX2 path.
- [A pass's first draft step](#a-passs-first-draft-step): the moves' copies and the head's catch-up as what delays it; the first draft step on a guess behind the output.
- [A long context's old keys and values in RAM](#a-long-contexts-old-keys-and-values-in-ram): every position's keys in RAM with a cache of the indexer's blocks in VRAM (`KEYHOLE_KVRAM`).

## Reading from the drive

- **Reading experts ahead on the next layer's router** (measured, exact mode). The next layer's
  router, applied one layer early, finds 62% of that layer's ten picks, but of the experts it names
  that RAM lacks, only 18 to 31% are then picked. Reading 5 a layer ahead gave 20.3 tok/s for 21.6;
  10 a layer, two layers ahead, 14.0 for 20.3. Taken out. (`results/qwen.md`, "Exact mode's SSD
  part".)
- **Each expert in one piece in the file** (measured on the model file's reads). One read of 2,764,800
  bytes takes 0.77 to 0.85 ms, three reads of 921,600 take 0.70 to 0.79: the time is bytes over the
  drive's rate however they are asked for. The 68 GB file was never written. (`results/qwen.md`.)
- **Guessing a token's misses from what the same token used last time** (replayed): 2.2 of 25.6
  misses caught, for 11.8 reads. (`results/qwen.md`.)
- **Reading ahead the router's runners-up, the experts it ranks just below its ten** (replayed on the
  router's recorded best 64 of four texts, exact mode). Of the 11th and 12th that memory lacks, 4 to 6%
  are picked at the next token and a quarter within 32. Read in the drive's idle time and never in the
  way of a waited read, the best rule (the 11th to 20th that the text has used lately, 33 to 53 reads a
  token) catches 8 to 11 misses a token but saves only 2.5 to 4.0 of 17 to 30, because its reads push
  other experts out of RAM: +4 to 6% on that ideal clock. Charged what the drive measured for a waited
  read beside reads ahead (1.72 ms for 1.07), the cheapest row is worth -0.1 to +0.2 tok/s and every
  larger one is slower. Knowing the next token's picks, the same idle time would give 34 tok/s: the
  budget is there, the foresight is not. (`results/qwen-ahead.md`.)
- **Making a waited read faster by holding reads ahead to five in flight** (measured, a scripted
  session). The waited read took 1.54 ms instead of 2.23, but five in flight give the drive too
  little: experts read ahead arrived late, a token waited for them 2.37 times instead of 0.87, and a
  token waited 6.16 ms in all instead of 4.76. Taking the newest read ahead first was worse too (5.17
  ms). The store stays as it is. (`results/qwen-served.md`, "What a read that a token waits for
  costs".)
- **The moves' leavers put back into RAM with ordinary stores** (measured, the code reply). Taking
  the experts a written token's moves push out of VRAM back from the GPU's copy instead of the
  drive gains with any stores, but joined into place with ordinary ones the lines went to memory
  while the next layers' CPU experts read RAM: 47.2 us an expert for 44.9, and the main thread's
  encoding 4.72 ms a token for 4.37. Stores that bypass the caches keep both where they were (44.3
  us, 4.40 ms), and that is what is built (`results/qwen-kernels.md`, the fifth pass).
- **A deeper line of reads for a short prompt's pieces** (priced, not built). A piece of 330
  positions keeps the drive busy 86% of its 4.8 s at 8 reads in flight, at 3.7 GB/s; 12 to 32 in
  flight give 4.8 GB/s to the drive alone where 8 give 4.4 to 4.7, and a read that a written token
  waits for then takes 2.3 ms for 1.7. The two together could not take 15% off a short read.
  (`results/qwen-kernels.md`, the fifth pass; `results/qwen-served.md`.)
- **Counting an expert as held only from the second token after its read** (measured). A token
  waited 4.71 ms instead of 4.76, and 0.4 to 1.8 points more picks were stood in for: the router
  wanted the expert again a token later, and it was still on its way. From the fourth token it was
  worse on every count. (`results/qwen-served.md`, "Two trials outside the store".)

## What RAM and VRAM hold

- **Rules for which expert leaves RAM beyond the one the engine uses** (replayed). The rule the
  engine keeps, a count of uses weighed against the time unused, reads 14% fewer experts than "the
  one unused the longest" on recorded routing (27.8 reads a token to 23.9), where a rule that knew the
  future would read 12.4. Nothing else tried closed more of that gap: what is missing is foresight,
  not a better rule. And in the engine, on two 250-token replies, the kept rule itself was worth a few
  percent either way. (`results/qwen-keep.md`; `results/qwen.md`, "A long prompt".)
- **The router's scores as an expert's worth in what RAM keeps** (replayed). An expert ranked 11th to
  12th (or 20th, or 32nd) counted as part of a use: 1.8% fewer reads at best (17.0 a token to 16.7 on
  code), worse as the runners-up weigh more. Being ranked just below the cut does not make an expert
  one that will be picked. (`results/qwen-ahead.md`.)
- **A warm-up recorded from the kind of text to be served** (replayed). Worth less than half a read
  a token of what is written, whatever its kind or length; the first prompt sets VRAM by its own
  picks and washes the start out. Under the moves the engine makes, the warm-up file moves VRAM's
  share by 0.3 to 0.5 points. (`results/qwen-keep.md`, "What the warm-up file is worth";
  `results/qwen-hot.md`, "The warm-up".)
- **A table of which experts are picked together** (replayed). At 8 moves a token it adds 0.3 points
  of VRAM's share on a real session, about 0.15 ms a token. It knows the next token; a move needs the
  next hundred. (`results/qwen-hot.md`, "Co-activation".)
- **The processor's cache as a tier** (measured): pull the next layer's likely experts from RAM into
  the CPU's cache while the GPU works. In the cache an expert takes 23 to 27 us instead of 44 to 46,
  but the best guess names only 48 to 51% of the CPU's picks with four read a layer. That would save
  about 1.06 ms a token on the code reply (0.83 with the lighter weights) before the tier's own costs:
  a second hand-off a layer, the next layer's router on the GPU, and two to four threads reading
  beside the rest. With those to pay, it was judged short of the 1 ms it had to clear, by a thin
  margin. It would come back with a guess that names 70%. (`results/qwen-kernels.md`, "The
  processor's cache as a tier, measured again".)
- **The processor's cache as a tier, built** (measured, the code reply, three jobs). The pool's
  lookers read a layer's first 3 experts by the next router run one layer early (41% of the CPU's
  experts named) into the cache while the GPU computes the layer's picks. The CPU's experts lost
  0.5 to 1.4 ms a token (43.8 us an expert for 45.6), but the main thread's encoding gained 0.7 to
  1.2: the token was 1.1 to 1.7% faster where the product of the hit rate and the cache's saving
  promised 3.7%. Not kept (`results/qwen-kernels.md`, the sixth pass).
- **Leaving out a layer's lightest experts** (counted on the router's weights). The ten weights are
  flat, from 22.6% of a layer's mixture down to 5.8%, and 90% of the weight needs 8.8 of the ten in
  every layer: there are no light ones to drop. (`results/qwen.md`, "What routing looks like".)
- **The same benchmark for every question** (a lesson, measured). On a reply that continues its own
  code prompt, VRAM already served 60 to 66% of the picks and moves gained nothing (32.7 tok/s
  without, 31.9 and 32.3 with 2 and 4), so moves were left off in the default mode. Replayed on a
  real session's routing, that left VRAM serving 16% of the written picks; the replay of sessions and
  then a scripted session showed what the code benchmark hid. (`results/qwen.md`, "Real sessions".)
- **Fewer moves a token** (measured). 4 moves for 8 made a session of short replies 7% faster (33.3
  tok/s for 31.0) and a long reply 4% slower (35.8 for 37.4): no number is better than 8 everywhere.
  (`results/qwen-served.md`, "Two trials outside the store".)
- **8 moves a token in exact mode** (measured): slower on every request, because each expert that
  leaves VRAM is read back on a drive the token waits for. Exact keeps 2. (`results/qwen.md`.)
- **Sharing a batch's buffers between kinds of layer** (priced). It would give about 80 experts'
  room, 0.1 to 0.3 ms a token. Against it: a mistake about which buffer is in use when would hide in a
  long piece, where the bits cannot be held against each other and only the picks and the KL stand
  guard. Not taken. (`results/qwen-kernels.md`, "A batch's rows".)

## Fewer bits

- **All fixed weights in 4 bits** (measured in the lab). KL 0.27 on 400 tokens of Wikipedia and the
  same most likely token at 88% of positions: six times llama.cpp's own rounding, and 70% of that
  damage comes from the last 41% of the bytes. Only two projections are cheap for their size, and
  `qwen-lean` takes those. (`results/qwen-lossy.md`, "Recommendation".)
- **The experts RAM holds in 3 bits** (measured in the lab; the engine computes the form). As far
  from exact as never waiting (KL 2.7e-2 for 2.9e-2 on the same tokens) for half of what never
  waiting saves; under never waiting it saves no time. Not built for this model.
  (`results/qwen-lossy.md`, "The experts in 3 bits".)
- **The output matrix in two steps** (measured in the lab): 4-bit scores, then the stored rows of
  the best candidates. A 4-bit score is off by up to 2.6 logits while the 20 best lie about half a
  logit apart, so no count of candidates is safe by argument; a rule that is safe given a measured
  bound needs 80 to 430 rows a token. Worth about 0.75 ms, and it would move every gate. Not built.
  (`results/qwen-kernels.md`, the third pass.)
- **Rounding a 4-bit copy against what its input is** (GPTQ on the file's IQ4_NL blocks, in the
  lab). On text it was not fitted on it moved the output 21% and 24% less than plain rounding (the
  diagonal alone, which is llama.cpp's importance matrix: 10% and 12%), and with less shrinking it
  learned its own text and did worse elsewhere. A fifth of a KL is less than choosing the layers
  gave. No copy was made. (`results/qwen-lossy.md`, "Rounding against the tensor's input".)
- **Experts of the 8-bit file beside the 4-bit ones** (measured on two kept replies; the speed
  replayed). With the 8-bit file's always-used tensors (`qwen-fixed8`), 1,715 experts in 8 bits, what
  VRAM holds of them, take the KL from the 8-bit file from 2.3e-2 to 1.5e-2 (code) and from 1.7e-2 to
  0.9e-2 (prose); the hot set in 8 bits would hold 36 to 56% of the picks and cost 15 to 21% of the
  written speed, and 8-bit experts in RAM cost more for fewer. Not built: the always-used tensors held
  most of the distance. (`results/qwen-mixed.md`.)
- **`qwen-lean`'s lighter weights as the default** (measured: one real job in the app, one run a
  mode). It wrote a token as fast as the default and was stopped unfinished after 13 minutes, having
  written 80% more than the default's whole job, which was done in 7; twelve modules a mode written
  to a spec told it from the default by nothing (4 of 12 passed every check, for 3). One job is not
  a verdict, but nothing measured makes it the default; it stays experimental. (`results/client.md`,
  "One job on every Qwen mode, in the app"; `results/qwen-code-by-mode.md`.)
- **Q4_0 instead of IQ4_NL, or a table of levels per class** (measured in the lab). Q4_0 moves the
  weights 0.99% of their energy where IQ4_NL moves them 0.70%, and the KL is a third higher; a
  fitted table would gain half a percent. (`results/qwen-lossy.md`, "In short".)
- **The 4-bit experts packed without loss** (measured on the file). An index holds 3.90 bits of its
  4: the best static code saves 5.4%, general compressors 0 to 2%, and a code of varying length
  cannot be read in place by the kernels. (`results/qwen-lossy.md`, "What no rounding gives".)
- **An expert as factors or as a tensor network** (measured on the file). At the 4-bit matrix's
  size, two factors are 55 to 59% from the weights and a sum of Kronecker products 59 to 60%, where
  the 4-bit rounding is 7.7%; a factored form as close as the rounding is 2.3 times as large. The
  singular values fall only from about 1.5 to 0.3. (`results/qwen-lossy.md`, "What no rounding
  gives".)

## Several tokens a pass

- **The drafting head in the default mode** (overturned on 2026-11-30, see the end of this entry) (measured, a scripted session and two replies, drawn as
  the server draws). 24.6 tok/s with the head in the session, 31.9 without (on 2026-11-26: 29.9 and
  30.3); 37.5 and 38.8, 30.4 and 37.8 in two pairs of a code reply. The server's sampling keeps 72%
  of the session's drafts, so it is not the drafts: a pass of four positions costs 3.7 steps in
  this mode, because the CPU's experts and the waits for reads, 59 of its 96 ms, are paid again for
  every position it checks, and only the GPU's part is shared. The head's room (847 experts) is
  about 8 ms of that. The head stayed on in
  exact mode only, where drawn as the server draws it gains 6% in the session's first five
  requests and 3 to 10% on two replies. (`results/qwen.md`, "The head in a session";
  `docs/qwen4-mtp.md`, section 14.) **No longer so since 2026-11-30:** with the checking run in two
  halves (the GPU on one half while the CPU computes the other's experts) and the moves packed
  beside the draft steps, the head is faster here too (the code reply about 61 tok/s for 51, a
  session about 47 for 42), and the default mode takes it.
- **A lighter drafting head for the default mode** (priced from the measured parts): its output
  over a list of tokens, about 100 to 115 experts' room back and shorter draft steps; no second
  embedding to take out of VRAM (the head's copy is in RAM); its experts in 2 bits, 228 to 256
  more. Together some 5 ms of a 96 ms pass, where breaking even on the code reply needs 17 (its
  3.05 tokens at a step's 26 ms) and costing a step needs 70: not built. A pass could only cost
  near one step if its further positions skipped the CPU's part, which makes their logits another
  computation and the text another mode's. (`docs/qwen4-mtp.md`, section 14.) Its output over a
  list was built and measured on 2026-12-04, below.
- **Drafts copied from the context** (prompt lookup, replayed on recorded sessions): 1.46 to 1.54
  tokens a pass alone, where the head gives 2.4 to 3.7 on llama.cpp. No substitute for the head.
  (`results/qwen.md`, "The head that proposes further tokens".) Beside the head it was built on
  2026-12-04 and kept: where a reply repeats the context it writes nearly twice as fast, and
  elsewhere as fast as before (`results/qwen.md`, "Drafts copied from the context"). Never waiting
  it lost and stays off (below, "The mode that never waits").
- **More drafts a pass** (measured): 5 and 7 drafts gained nothing on code (45.3 and 42.5 tok/s for
  45.24 with 3), because the CPU's part per position does not fall with a pass's length.
  (`results/qwen.md`.)
- **A lower floor or deeper drafts for Qwen4-35B-A3B's 4-bit experts** (measured, 2026-12-04): there a
  further position costs 1.8 to 4.0 ms against a token's 8 to 9, so drafting more looked cheap. On
  600 tokens after the code prompt (the most likely token, `qwen4-35b-q4`'s settings, one run each):
  three drafts at a floor of 0.7, 0.5, 0.35 and 0.2 wrote 121.87, 121.66, 120.83 and 119.64 tok/s
  (2.01 to 2.33 tokens a pass); five drafts at 0.3, 121.09; seven at 0.3 and 0.15, 119.76 and 114.68
  (2.36 and 2.45 tokens a pass). The head's later drafts are kept too rarely, and a pass's fifth
  position cost 4.4 ms. Its drafts are kept about as often as llama.cpp keeps them with the same
  head (always three drafts there: 52% kept; here 55 to 57% at a floor of 0.2), so its acceptance
  is the head's own, not a different way of chaining its steps. (`results/qwen4-35b.md`.)
- **Six drafts a pass by default, past the third only where the head is sure** (measured,
  2026-12-04): since the checking run went in halves a pass costs less, and on the code reply
  never waiting six drafts at a floor of 0.7 past the third wrote 67.4 tok/s against 64.3 with
  three, the same text in three alternating pairs. But with the Swift adapter the same reply was
  2% slower (63.0 against 64.2), prose and the scripted session were no faster (the session 44.5
  and 41.2 tok/s against 43.5 to 48.1: the tokens past a pass's fourth cost 25.5 and 36.5 ms each
  there, more than a written token's 22.5 and 24.3), and the three further copies of the state
  (354 MB of VRAM, 129 experts) stood in for 5.8% of the code reply's picks against 5.6%. Also
  lost: seven drafts (65.4 to 65.8 against six's 66.8 to 68.0), five (65.75), seven with no floor
  (50.98); and a gate that drafted past three only while the passes' own times said it paid (three
  sessions 44.8, 43.4, 45.7 tok/s). The default stays three; the floor past the third holds for
  `--draft` above three. (`results/qwen.md`, "Deeper passes where the head is sure".)
- **The moves' copies out of VRAM on a compute queue** (measured, 2026-12-01): a second lane beside
  the copy engine, the copies out in chunks on an async compute queue, each chunk's copies into
  VRAM on the copy engine waiting for its own by a semaphore, so that both directions run at
  once. The checking run's wait for the copies fell from 1.5 to 0.4 ms, but the draft steps
  slowed from 6.6 to 8.1 ms a pass: the compute queue's copies run on the units the steps run on.
  The code reply with the head, 52.7 and 52.6 tok/s against 54.1 and 55.8 with the copy engine
  alone. Taken out; the copy engine alone stays. (`results/qwen.md`, "The moves on the copy
  engine".)
- **Streaming stores for the moves packed into VRAM** (measured, 2026-12-02, `kbench bar`): stores
  that skip the CPU's caches, into the VRAM the CPU maps, packed a pass's 26 experts in 3.94 ms at
  15 threads (18.2 GB/s) and 4.13 at 8, against 3.43 and 3.62 with plain stores. Plain stores
  stay. (`results/qwen.md`, "The moves packed straight into VRAM".)
- **The head's output over a list of tokens as the default** (measured, 2026-12-04,
  `KEYHOLE_HEAD_LIST`): the first 65,536 tokens by number and the special ones, never waiting. The
  code reply 66.26 to 67.16 tok/s against 62.35 to 64.29 (three jobs), from shorter draft steps and
  96 more experts in VRAM; but prose wrote 2.64 to 2.74 tokens a pass against 2.75 and 3.00 and was no
  faster (49.81 to 53.84 tok/s against 53.20 and 54.90), and the code reply with the Swift adapter
  59.25 against 59.29 (3.16 tokens a pass against 3.26). At 32,768 the code reply lost (61.77 tok/s,
  3.17 tokens a pass). A list by number covers prose too thinly; a list ranked by counts needs a
  corpus the records do not have. The switch stays, off unless set. (`results/qwen.md`, "The head's
  drafts over a list of tokens".)
- **The next layer's mask made before B's experts** (measured, 2026-12-04): in a pass's checking run
  in halves, never waiting, B's part wrote the next layer's mask, with an event of its own, before
  computing B's experts (the store's state there is the one after them, so the bits held). The GPU's
  wait for the mask fell from 6.1 to 7.0 ms a run to 0.1, but A's runs of the next layer then stood
  where B's CPU part is short: the layers 41.51 and 42.80 ms a pass against 42.07 and 43.42, inside
  the 0.8 ms that two runs of the same schedule differ by. Taken out. (`results/qwen.md`, "A pass's
  checking run, part by part".)
- **B computing A's experts first** (measured, 2026-12-04): in halves an expert both halves pick is
  read twice (a pass of four in one piece computes its experts in 25.6 ms, in halves 28.8). B took
  A's experts first, the last A computed first, while they might still be in the processor's cache:
  B's part 18.07 ms a run against 17.78 without. Taken out. (The same section.)

## The mode that never waits

- **Waiting less than for a layer's heaviest missing pick** (measured, scripted sessions). The
  rules that wait 2.2 ms a token or less made the session a fifth faster, but part of that gain was
  replies that thought longer, and thinking writes faster a token than calls. And 2 to 6 of a
  session's eight replies then ran to their limit without a tool call, against 0 or 1 under the
  rules that wait 3.3 ms or more. Judged by hand on one request in each mode, the model did worse
  under the fast rule. The flags stay in the engine; no launcher uses them. (`results/qwen-kernels.md`,
  "What a token that never waits still waits for"; `results/qwen.md`.)
- **Other stand-ins** (measured on 250 tokens). Leaving a missing expert out and rescaling the other
  nine: KL 5.2e-2 on the code reply, for 2.3e-2 with the best held expert standing in. Leaving it
  out without rescaling: 3.4e-2. (`results/qwen.md`, "Never waiting for the SSD".)
- **Never waiting on Qwen4-35B-A3B** (measured, 2026-12-04, 250 tokens). VRAM and 24 GB of RAM hold
  9,834 to 10,379 of its 10,240 experts, so a written token reads under one expert from the drive
  and never waiting has almost nothing to stand in for: 73.0 to 73.8 tok/s for exact mode's 71.6 to
  72.4 on the code reply, and with the head 73.1 to 77.0 for exact mode's 77.8 to 80.3, with another
  reply. Exact mode with the head is the faster of the four there. (`results/qwen4-35b.md`, "Speeds".)
- **The experts' VRAM buffers mapped for the CPU, on Qwen4-35B-A3B** (measured, 2026-12-04). Past
  about 2,900 of its experts (9.7 GB) in mapped buffers, the GPU's experts take twice as long (9.34
  ms a token for 4.32) and the code reply is written at 52.7 tok/s for 72.9 and 73.4 with
  `KEYHOLE_BAR=0`; under that size the mapped buffers are as fast. Its `chat.sh` words set
  `KEYHOLE_BAR=0`; why the size matters was not looked into. (`results/qwen4-35b.md`, "VRAM the CPU
  writes".)
- **Drafts copied from the context, never waiting** (measured, 2026-12-04, `KEYHOLE_LOOKUP=1`
  against 0). On Flash-Next their four further copies of the recurrent state take 170 experts'
  room, and more picks are stood in for on every text: the code reply 5.9% against 5.7% and further
  from exact (241 of 249 positions with exact's most likely token against 242, KL 2.04e-2 against
  1.47e-2), prose 6.4% against 6.2%, the scripted session 10.83% against 10.09%; and it was slower
  there (59.60 against 60.16 tok/s, 42.31 against 43.32, the session 39.9 and 41.8 against 42.8 and
  44.3). Faster only where a whole file is written again (56.08 against 54.79, an edit's old lines
  61.24 against 57.53), as a pass's fifth to eighth positions cost 13 to 14 ms each in this mode.
  Capped at the head's own three drafts (no state copy more) they changed nothing on code and prose
  and gained nothing on the file written again, where the head alone keeps 3.97 tokens of a pass of
  four. On Qwen4-35B-A3B's 8-bit file the code reply moved further from exact with them (246 against
  248, KL 2.60e-3 against 2.24e-3; capped, 248 and 2.43e-3), though a file written again was 14 to
  33% faster. Off unless set. (`results/qwen.md`, "Copied drafts never waiting".)

## Prompts

- **Smaller batches, to give VRAM to experts** (measured). Batches of 512 and 256 positions free 116
  and 173 experts' room, but read the code prompt at 78 and 64 tok/s instead of 112 (111.8). A reply
  would have to be 13,000 tokens long for 512 to pay. (`results/qwen-kernels.md`, "A batch's size".)
- **Larger batches as the default** (measured). Batches of 2,048 read a 2,743-token text at 176.5
  tok/s for 150.7 and 154.8 (15.5 s for 18.2 and 17.7: 14 to 17% faster) and the code prompt at 143
  tok/s for 110 and 109; one piece of 2,048 takes 24% less than two of 1,024, and the drive reads 25%
  fewer experts. But a batch of 2,048 takes 247 experts from VRAM, which costs a session's replies
  about what it gives its reading. It is a flag. (`results/qwen-read.md`, "The batch's size".) The way
  round it is a switch: with `KEYHOLE_LEND` the rows' part past 1,024 positions holds experts while no
  longer piece runs, which keeps all but 13 to 30 of the experts (`results/qwen-read.md`, "The batch's
  rows lent to experts").
- **Those lent rows in the launchers' modes** (measured, three runs a job). The reply after a lent
  read was slower than the replies without the switch differ among themselves, or stood in for more
  of its picks, in six jobs of eight: in exact mode 3.7 to 6.0% slower, with VRAM holding 24 to 28
  experts fewer, and even after RAM was made whole again within three tokens. No launcher word sets
  it. (`results/qwen-read.md`, "The refill that leaves RAM whole".)
- **Rows of its own for a pair's second piece** (measured, then replaced). Two pieces a layer at a
  time (`KEYHOLE_PAIRS`) read a 12,500-token prompt in 24 to 25% less time, but the first build kept
  the second piece's x and h′ in rows of its own, 20 experts' VRAM: in three pairs of runs the reply
  after the read wrote 4 to 11% slower, with 0.4 to 0.9 points less of its picks in VRAM (on loads
  whose hot sets also differed by Windows' budget). Those rows now wait in the attention's and the
  n-gram layer's rows, which no run uses meanwhile; the switch is off until the reply after a read is
  shown no slower. (`results/qwen-read.md`, "Two pieces a layer at a time".)

- **Other shapes of a batch's workgroups** (measured, kbench `qshapes` and `qmany`, a piece of 1,024 at
  Qwen4-35B-A3B's shapes, every one a step's bits). Of rows x positions 8 × 8, 4 × 8, 8 × 4, 4 × 4, 2 × 8
  and 4 × 16, a piece's products took 635, 424, 448, 522, 683 and 601 ms; the experts by expert 8.9,
  5.6, 6.5, 6.8, 7.5 to 9.0 and 9.4 ms (2 × 32 24.9, 32 × 2 15.8). 4 × 8 is built for both.
  (`results/qwen-read.md`, "Qwen4-35B-A3B's read: the GPU's part".)

## Small things on the GPU

Each of these kept the bits and did not pay, or moved the bits for nothing
(`results/qwen-kernels.md`, "What was tried and did not help" and "Tried on the GPU's side and not
kept"):

- IQ4_NL's table of levels in workgroup memory: the small products 0.27 ms faster, the VRAM experts
  0.6 ms slower.
- A layer's two GPU passes as one: 10.83 ms for 10.90, inside the runs' spread.
- The delta rule's walks asked for 8 rows at a time: 11.95 ms for 11.97, and the bits moved.
- The attention's scores a key a workgroup: 0.43 ms for 0.46 alone, and not the same sums.
- At Qwen4-35B-A3B's shapes (`results/qwen-kernels.md`, the ninth pass; kbench, ms a step or a run
  on the GPU's clock):
  - A step's attention with a head's columns cut among four workgroups: the same bits, 7.09 ms for
    7.09 up to the picks, a run of 4 9.52 for 9.36.
  - The VRAM experts' gate and up asking for 2 or 4 steps of a thread's walk at a time: 3.10 and
    2.88 ms for 2.65 as it was (all 8 at once: 2.27, kept); with 4 rows a workgroup: 2.55 for 2.27.
  - The same 8 steps ahead with the add left to the compiler: 14,322 of 49,152 words other than the
    kernel's; written as one `fma`, the same bits.
  - A run of 4's products asking ahead: 9.52 + 4.06 ms for 9.09 + 3.74.
  - The router's bf16 product asking for all 8 steps: 7.03 ms for 7.09, a run of 2 7.78 for 7.62.
- At Qwen4-35B-A3B's shapes, the tenth pass (`results/qwen-kernels.md`; kbench, 30 runs, ms up to
  the picks):
  - The write-backs with all of a thread's elements asked for at once, held in registers for the
    norm: 6.29 and 6.27 ms a step for 6.49 and 6.43, but the sum of squares did not keep its adds
    (Qwen4-35B-A3B's 4-bit gate moved at its ninth token; with γ, or x and γ, asked for before the
    fold, a third of n's words moved). Only the norm's loads asked for at once kept the bits, and
    gained nothing: 6.39 and 6.30 for 6.36 and 6.35. (Built with the bits kept in the fourteenth
    pass, once the driver's machine code showed the order of its adds and of the norm's products.)
  - The mixers' low-rank step, up product and output in one kernel of two positions a workgroup for
    a short run: 7.02 and 7.15 ms a run of 2 for 7.07 and 7.10 as three kernels (one workgroup a
    position: 6.97 and 7.01, kept); of four positions a workgroup it gave other bits.
- At Qwen4-35B-A3B's shapes, the fourteenth pass (`results/qwen-kernels.md`; kbench, 30 runs, ms a
  step up to the picks):
  - A step's delta rule with each column of the state held in registers (the kernel runs of more
    than one position now take): the same bits, 6.47 and 6.55 for 6.38 and 6.52. It uses 256
    registers and spills 64 to 80 bytes a thread; alone, 30 of them took 0.31 ms for 0.35, in the step
    0.60 for 0.57.
  - A step's delta rule with its state asked for at the kernel's start, every row of a thread's
    column at once, its walks as they were: the same bits, 6.48 and 6.49 for 6.41 and 6.44.
  - The written-out write-backs with each n written (x scale) γ as the source has it: the driver,
    with γ asked for before the fold, made it (x γ) scale, and a third of n's words moved (2,814 of
    8,192 on a step); a select on a condition no workgroup fails (s < 4) did not stop it, the
    driver saw through the select. A second use of each x scale did.
- At Qwen4-35B-A3B's shapes, the fifteenth pass (`results/qwen-kernels.md`; kbench, ms):
  - A step's delta rule with a head's 128 columns among four workgroups of 32 threads (128
    workgroups for 32), each making the head's q and k norms itself, the output's norm left out
    (it would need a dispatch of its own): 0.342 alone for 0.357, 0.572 and 0.576 in the step for
    0.562 and 0.586; the layers up to their picks 6.33 and 6.40 for 6.32 and 6.29. Four times the
    workgroups read the state no faster: what a step's delta rule waits for is in each thread's own
    walks, not in how many of the card's units read the state.
  - The router's picks by ranks and merges (built): the picks 0.06 ms a step less in the step, but
    `kbench engine` read a step's layers up to their picks at 6.47 and 6.41 for 6.40 and 6.38, inside
    its spread.

## A step's commands and a prompt's trades

Measured on Ornith-1.5-35B-A3B's code prompt, after a step became one submission made during the step
before (`results/archive/ornith.md`, "One submission a step"), whose first step after a prompt still goes a
layer at a time and comes 18 to 22 ms after it where it came after 12 to 14:

- **Encoders filled with a step's commands at the load** (measured). Eight, dropped unsubmitted: each
  took 12.4 to 14.6 ms to fill, and the first step after the prompt still spent 10.1 to 10.5 ms making
  the next one's commands, where a later step spends 1.4 to 2.0. Run once on the GPU before they were
  dropped (every event set first, the state zeroed after): 10.9 ms. The driver records slowly until a
  large submission has run, whatever wgpu's encoders hold. Not kept.
- **The next step's commands made all at once after the first step's layers** (measured): 11.9 ms,
  as between them. **The first step's own commands made at once and sent as one submission**: 13.3 ms
  for its own, after which the next step's took 2.4; the token no sooner. Not kept.
- **The prompt's last piece making the next step's commands** while it waits for its readbacks
  (measured): the first token 18 ms after the prompt, as without it. Not kept.
- **The scratch for the 35B's pieces** (measured, the code prompt by expert): RAM's experts that 2 to
  32 of a piece's positions picked, computed on the GPU through the scratch as Flash-Next's long pieces
  do. 429.43 tok/s at 32, 422.79 at 16, 413.04 at 8, 394.18 at 4, 384.69 at 2, where none gave 429.06:
  each round's copy from RAM waits in the queue behind the VRAM experts, and the packing takes the main
  thread. The 35B has no scratch, and its pieces keep a step's bits (`results/archive/ornith.md`, "Reading a
  prompt").
- **The delta rule with its state in registers** (measured, priced): each thread's column of a value
  head's state held across a piece's positions instead of read from VRAM twice a position. The layers
  up to their picks 34.5 ms a layer of a piece of 1,354 for 37.6, the prompt 519.72 tok/s for 485.81 to
  490.20; but no form of its three sums gives the kernel's bits (24 tried, `kbench rewrites delta`),
  so every hash of both models would move. Not taken. (Taken for runs of more than one position in
  the fourteenth pass: the driver never forms the source's δ, and the row written as its machine
  code has it gives every bit; `results/qwen-kernels.md`.)
- **A prompt's piece that trades nothing with VRAM** (`--trades 100000`, measured): the prompt read at
  285 tok/s for 395 (the CPU's experts 66.6 ms a layer for 35.2, the trades' own 7 ms a layer saved),
  and the reply after it at 84 for 121, VRAM holding 41.6% of its first token's picks for 96.2%. The
  trades stay.

## Small things in the server

- **Qwen's own sentence before the end of thinking at the cap**, instead of the bare end tag: no
  difference in what the model did in three pairs, and 22 more tokens. The close is bare.
  (`results/client.md`, "A cap on how long a reply thinks".)
- **Temperature 0.6 for code**, the setting Qwen3.6's card gives for precise coding: it changed no
  call and no task; the server samples at the model file's 1.0. (`results/client.md`, "A tool that
  writes a file"; `docs/prior-art.md`, "Sampling for code".)
- **A history written by a script, to show the model copying the server's note into a new call**
  (measured, on the build before the note left the call, `lab/shed_copy.py`). In a real session the
  model wrote the note a shed step showed in place of a long argument as the whole command of 5 of 23
  calls; that session's own request, replayed, did so in 3 of 17 replies. Three histories of the same
  shape written by the script, a page of this repository's app written into a folder with a patch
  script in a heredoc among the short steps, did not: the model checked the modules' syntax or read a
  file (0 of 5 replies), fixed a slip with Edit (0 of 12), and after a write cut by the limit and
  finished as that session's was (0 of 6). What in the real history drew the copy was not found; its
  record measures on the real request. (`results/client.md`, "The server's note in a new call".)

## The machine

- **Heat as why the CPU's experts slow in a sitting** (measured): 33 minutes of `kbench drift`,
  every expert of 4 GB read and computed again and again on 16 threads, 15 of those minutes with
  the GPU busy beside it, read 66.3 to 66.8 GB/s (41.3 to 41.6 us an expert) at its start and at
  its end, the processors' clock steady. The guess that DDR5 refreshes twice as often above 85 °C
  did not show; the temperatures were not read (HWiNFO64 needs an administrator). What did slow
  the CPU's experts by 7 to 8%: the drive reading into RAM beside them (5.3 to 6 GB/s took 4.8 of
  the CPU's 67), which the never-waiting mode does through a whole reply. (`results/qwen-kernels.md`,
  "Whether the rate drifts in a sitting".)
- **The fabric clock at 2,133 MHz** (measured): the RAM read 61 to 63 GB/s as at 2,000, and the
  engine's CPU took 45.2 us an expert against 45.7. (`results/qwen-kernels.md`, "The RAM's rate".)

## The CPU's kernels

- **A decode by shifts for the AVX2 path** (measured, 2026-12-05, on the reference PC with
  `KEYHOLE_SIMD=avx2`): one byte shuffle placing every weight's code where shifts of 32-bit lanes
  take out each vector of 8, then one lookup of all 32 levels, for the kernel's two lookups, two
  moves and four widenings. The same bits, and slower: 2.124 ns a block in the cache for 1.680, 49.1
  us an expert from RAM on 8 threads for 42.7. Taken out. (`results/avx2.md`, "Tried and dropped".)

## A pass's first draft step

- **The moves' copies and the head's catch-up as what delays a pass's first draft step** (measured):
  Qwen4-35B-A3B's 4-bit word with its head, an event the GPU sets as the step begins. As main, the
  first step began 0.143 ms after its submission after a pass of one position, 0.209 after a checking
  run, a later step 0.012. With the catch-up behind the output and a pass of one position's moves on the
  copy engine, 0.163 and 0.157: the catch-up was 0.05 ms of it, the moves' copies none. The rest is the
  GPU beginning late after the idle of the CPU's picks. (`results/qwen-kernels.md`, "The twelfth pass".)
- **The first draft step on a guess behind the output, as the 3.6% it was priced at** (measured): built
  and kept (`KEYHOLE_GUESS`), the guess holding at 360 of 361 passes with the most likely token on
  `chat.bin`. The first step's wait went from about 0.5 to 0.01 ms a pass and drafting 0.23 to 0.51 ms
  shorter, but a pass of `chat.bin` only 0.0 to 0.3 ms: the moves' packing, which ran in the first
  step's shadow, is waited for (0.02 to 0.05 ms a pass to 0.13 to 0.17), and the checking runs of two and
  three positions left the GPU waiting 0.1 to 0.4 ms longer for the CPU's sums, not explained. On
  `chat.bin` 116.02 tok/s against 115.59 and 114.25 in one job, on the code prompt 136.69 and 134.62
  against 135.02 and 130.83: 1 to 2%. (`results/qwen-kernels.md`, "The thirteenth pass".)

## A long context's old keys and values in RAM

- **Keeping every position's keys and values in RAM and a cache of the indexer's chosen blocks in VRAM**
  (`KEYHOLE_KVRAM`, built and kept apart from the engine as it ships). The sparse attention reads at most
  2,048 positions a layer a token, and the choices repeat: of a written token's 512 blocks a layer at
  100,000 positions, 91.5% were chosen by one of the 64 tokens before. So a cache of 8,192 blocks beside
  the last 8,192 positions misses about 11 blocks a layer a token, fetched over the card's link by the
  GPU (25 to 28 GB/s), and no expert leaves VRAM for the keys past 41,984 positions. Exact: the
  attention reads the same numbers. Qwen4-35B-A3B's 4-bit-experts file with its head, a context of
  262,144 with 16-bit keys, 400 tokens written after the prompt, one run each:

  | positions | keys | experts in VRAM at the end | written | VRAM's share of picks | ms a pass | the prompt read |
  |---|---|---|---|---|---|---|
  | 96,000 | in VRAM | 3,944 | 167.49 tok/s | 82.5% | 20.7 | |
  | 96,000 | in RAM | 4,564 | 178.27 tok/s (other text) | 86.1% | 21.4 | 1.5 to 2.7% slower |
  | 230,000 | in VRAM | about 2,365 | 100.85 tok/s, 1.56 a pass | 78.8% | 15.5 | 620.27 tok/s |
  | 230,000 | in RAM | about 4,565 | 104.12 tok/s, 1.53 a pass | 91.9% | 14.7 | 600.16 tok/s |

  At 230,000 positions a pass is 5% shorter: the GPU waits for the CPU's experts 0.69 ms a token for
  1.58, against 0.22 ms more of its own layers (the choice of each block's slot and the fetch) and 0.25
  of the CPU's encoding of two more dispatches a layer. At 96,000 the cost is there and the experts kept
  are seldom read: without the head 86.96 and 86.68 tok/s against 90.67. A real session at 262,144
  spent about half of its writing under 100,000 positions, a fifth past 200,000: on balance no gain.
  Left on its branch; what it would need: the fetch and the slots' choice skipped while every block
  is in VRAM, so that it costs nothing until the context passes its cache, and contexts past 262,144,
  where keys in VRAM no longer fit (`results/qwen4-35b.md`, "What a long context costs a token").
  Commands: the 230,000-token prompt is the 120,000 tokens of this repository's text of
  `results/qwen4-35b.md` ("16-bit keys and values at 120,000 positions") and 110,000 more of its
  records and code; `KEYHOLE_KV16=1 KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0
  KEYHOLE_TABLE=1 KEYHOLE_HEAD_LIST=65536 [KEYHOLE_KVRAM=1] $E run MQ4E WARM PROMPT --tokens 400 --ctx
  262144 --ram-gb 16 --batch 1024 --head HEAD`. The written tokens part after a few (with the switch
  the experts sit in other slots, and a long piece adds its VRAM experts in slot order), so tok/s
  compares two texts; ms a pass and the parts compare the work.
