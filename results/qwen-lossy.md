# Qwen3.8-Flash-Next: what fewer bits cost the output

**Status:** A lab study (2026-11-25) of what storing a class of the model's weights in fewer bits costs the output, with later sections to 2026-11-28. Its recommendations were taken up or measured afterwards: see "Since then, in the engine" (the 4-bit copy of two projections is built behind `KEYHOLE_IQ4`, off by default) and the sections after it. Numbers of the day: [now.md](now.md).

In this file: [In short](#in-short) · [The table](#the-table) · [Recommendation](#recommendation) · [Since then, in the engine](#since-then-in-the-engine-2026-11-26) · [Which layers get the 4-bit copy](#closer-to-exact-which-layers-get-the-4-bit-copy-2026-11-26-the-night) · [What no rounding gives](#what-no-rounding-gives-the-experts-packed-without-loss-and-as-factors-2026-11-28)

2026-11-25. A lab study (`lab/qwen4_lossy.py`), no engine code, 30 rig jobs of at
most 120 s. Nothing here has been repeated. The question: what does the output
lose when a class of this model's weights is stored in fewer bits? Two parts: the fixed
weights every token reads (4.61 GB in VRAM, 8.4 of the GPU's ms) in 4 bits, and the experts
RAM holds in 3 bits.

`MAIN`, `C`, `PYCPU`, `MFLASH` as in `results/README.md`; `L = $PYCPU -I lab/qwen4_lossy.py`. Every
`run`, `prep`, `table` and `routers` below is a rig job; `run` and `prep` resume, so "until
done" means the same command again.

## In short

1. **One thing is free: the routers in bf16.** All 62,914,560 router weights are bf16 values
   stored as f32. 126 MB a token less, the room of 46 experts, and exact mode stays exact.
2. **Everything else changes the output, and the text decides how much, not the variant.**
   On the stored prose and code prompts (46 and 55 tokens) every 4-bit class looks nearly
   free (KL 1e-3 to 6e-3, the top token the same at all but one or two positions). On 400
   tokens of Wikipedia the same variants are 40 to 140 times further from exact.
   llama.cpp's own 8-bit rounding behaves the same way (KL 4e-4 on the short code prompt,
   4.4e-2 on Wikipedia), so every row below stands beside that rounding on the same
   tokens. **A lossy mode judged on a short prompt is not judged.**
3. **Two tensors are cheap for their size: `attn_qkv_gate` and `attn_q`**, the projections
   into the linear attention and into the attention. Together 944 MB a token less (half of
   all that 4 bits can save, 1.9 ms, the room of 341 experts). On the 250 tokens the exact
   engine wrote after the prose prompt they cost what llama.cpp's rounding costs (KL 9.3e-3
   for 9.1e-3) and a third of what never waiting costs there (2.9e-2); on Wikipedia and on
   code read as text, 1.4 to 1.8 times llama.cpp's rounding.
4. **The other 669 MB (`ssm_out`, `attn_output`, the mixers, the shared experts) triple the
   damage.** All four classes in 4 bits: KL 0.27 on Wikipedia, the same top token at 88%;
   6 times llama.cpp's rounding, twice never waiting on the engine's own text. What writes
   into the residual stream is dear, what projects out of it is cheap.
5. **The output matrix has the smallest KL (4e-3 to 1.1e-2 on every text, nothing amplifies
   it) and flips the most top tokens**: 8% of positions on the engine's own text and on
   code, most of them at near ties. In 4 bits alone it would make exact mode write other
   text; with the exact rows for a few candidates (idea 9) it is free.
6. **IQ4_NL is the form.** It moves the weights by 0.70% of their energy where Q4_0 moves
   them by 0.99%, and the output follows (KL a third higher with Q4_0). A table of 16
   levels fitted per class would gain half a percent of that error: no reason to make one.
7. **The recurrent layers forgive as much as the others.** On three texts of 250 to 400
   tokens the distance of the 4-bit linear attention does not grow along the text; it falls
   on two of them, as llama.cpp's rounding does.
8. **The experts in 3 bits: the table is made and the engine computes it** (`engine check`:
   6.59e-7). With RAM's experts in 3 bits and VRAM's as stored the output is as far from
   exact as never waiting is (KL 2.7e-2 for 2.9e-2 on the same tokens), for half of what
   never waiting saves. With all experts in 3 bits, a little further (3.0e-2).

## How it was measured

A variant is the lab's reference (`lab/qwen4.py`, f32, the model exactly) with some tensors
read in another form. It runs over the tokens of an exact pass (teacher-forced) and is
compared with that pass, position by position:

- **KL** of the next-token distribution, KL(exact ‖ variant) in nats over the whole
  vocabulary, averaged over positions;
- **same top token**: the share of positions where the most likely token is the exact one;
  and **flips at a lead over 0.3**: how many of the flips are at positions where the exact
  pass's first token leads its second by more than 0.3 nats (llama.cpp's own flips on the
  short prompts were at leads of 0.007 to 0.29);
- **picks changed**: the share of the exact pass's expert picks (48 layers × 10) the variant
  does not make, and **their weight**: the share of a layer's routing weight those carried;
- **last residual off**: the relative distance of the residual after layer 47.

`lab/qwen4_lossy.py` runs all variants of a call through a layer together, so that they share
the experts they pick (most of a pass's time); `exact` is always one of them, so every
comparison is with a pass made by the same code on the same day. `lab/qwen4.py` is not
touched: a subclass reads the bytes itself.

```
$L selfcheck                                   no model: Q4_0, Q8_0 and IQ4_NL as llama.cpp b12675 rounds them (48 of 48 blocks as its loop)
$L sizes                                       no model: bytes a token by class and form; after prep, what each form does to the weights
$L routers MFLASH                              under half a minute (not timed alone)
$L prep MFLASH 100 [idx]                       until done (3 jobs, 200 s in all): IQ4_NL copies of the fixed tensors -> C/qwen-lossy/iq4/ (2.1 GB)
$L table MFLASH                                under a minute (not timed alone): the experts' 8 levels -> C/qwen-lossy/levels8-qwen.bin
$L run MFLASH TOKENS.json OUT 100 [--tokens N] [--top-k N] [--out iq4,q4] VARIANT ...        until done
$L adopt C/qwen-ref/TEXT-like-cpu OUT like-llama-cpu      a stored pass of lab/qwen4.py as a row (also TEXT-exact as stored-exact)
$L report OUT[@SKIP] [OUT ...]                 no model: the tables below
```

Is the tool right? Its exact pass against the passes that exist:

| check | result |
|---|---|
| against the stored exact passes (`C/qwen-ref/{prose,code,qa,qa-k8}-exact`, rotary angles in f64 then) | every pick the same; KL 2e-13 to 3e-12; residual 1e-6 apart |
| against the routing kept of the 2,150-token pass (`C/qwen-long/wiki-2150-routing.npz`), its first 400 tokens | all 192,000 picks the same; weights within 1.4e-5 |
| against the exact engine's kept run (`$L kept C/qwen-engine/exact-prose-250.bin C/qwen-lossy/prose250`) | KL 1.8e-12, the same top token at 250 of 250 |
| the IQ4_NL quantizer on a tensor that already is IQ4_NL (`prep`'s first line) | 99.47% of its blocks come back the same |
| the same variant made twice, in two directories (`C/qwen-lossy/prose`, `C/qwen-lossy/repeat`) | the same row to every digit printed |

The third line makes the engine's kept run and the lab's exact pass one base: a row here
stands beside the engine's own check of never waiting, which followed that run.

The texts, and what llama.cpp's rounding does on each (`like-llama-cpu`: the stored weights
with activations rounded to 8 bits as llama.cpp's CPU code rounds them, `lab/qwen4.py`'s
`--like-llama-cpu`; on the three prompts the real llama.cpp is 8.4e-4, 4.0e-4 and 2.8e-2 from
exact, so this pass stands in for it well):

| text | tokens file | positions | llama.cpp's rounding: KL | same top token | picks changed (their weight) |
|---|---|---|---|---|---|
| prose prompt | `C/qwen-ref/prose-tokens.json` | 46 | 9.5e-4 | 46 of 46 | 4.2% (2.6%) |
| code prompt | `C/qwen-ref/code-tokens.json` | 55 | 4.0e-4 | 55 of 55 | 8.8% (6.7%) |
| question and answer | `C/qwen-ref/qa-tokens.json` | 49 | 2.8e-2 | 47 of 49 | 6.7% (4.3%) |
| Wikipedia | `C/qwen-long/wiki-2150-tokens.json --tokens 400` | 400 | 4.4e-2 | 94.0% | 4.7% (2.9%) |
| code read as text (the start of `tiers.rs`) | `C/qwen-lossy/code400-tokens.json` | 400 | 4.9e-2 | 92.2% | 8.1% (5.3%) |
| the 250 tokens the exact engine wrote after the prose prompt | `C/qwen-lossy/prose250-tokens.json`, report `@45` | 251 | 9.1e-3 | 95.2% | 4.8% (3.2%) |

(`code400-tokens.json`: the first 400 tokens of `C/qwen-engine/code.bin`. `prose250-tokens.json`:
the 296 tokens of `C/qwen-engine/exact-prose-250.bin`, 46 of prompt and 250 written; never
waiting was judged on exactly these, `results/qwen.md`: KL 2.9e-2, the same top token at
92.8%.) Two things to read off this table before any variant:

- **llama.cpp, as everybody runs this file today, picks another top token than the exact
  model at 5 to 8% of the positions of a longer text.** The "4e-4 to 3e-2" of the short
  prompts is its lower end.
- **Changed picks are common and say little by themselves**: rounding alone changes 4 to 9%
  of them, carrying 3 to 7% of a layer's weight. Never waiting gives up 5%, but there a
  heavy expert may be the one replaced (26% of its misses are among a layer's three
  heaviest, `results/qwen.md`); here 85 to 90% of the changed picks are the three
  lightest of the ten and 1 to 2.5% one of the three heaviest (`$L ranks C/qwen-lossy/wiki400
  like-llama-cpu`: 0.2, 0.3, 0.4, 0.7, 1.3, 2.6, 4.5, 9.8, 22.5, 57.7% by rank; the two cheap
  tensors and the 3-bit experts alike).

How much two rows may differ by chance: on the code text, all experts in 3 bits and all but
VRAM's 7% in 3 bits are nearly the same variant, and they come out 15% apart in KL (0.092
and 0.106) and 3 points apart in the top token. Smaller differences between rows are not
findings.

## What the bytes are

`$L sizes` (from `C/qwen4exp-tensors.txt`; "experts" is the room in experts of 2,764,800 bytes):

| class | tensors | stored | bytes a token | in 4 bits | saved | experts |
|---|---|---|---|---|---|---|
| `attn_qkv_gate` (linear attention: into q, k, v and the output gate) | 36 | Q8_0 | 1,604,321,280 | 849,346,560 | 754,974,720 | 273 |
| `ssm_out` (linear attention: out) | 36 | Q8_0 | 601,620,480 | 318,504,960 | 283,115,520 | 102 |
| `attn_q` (attention: queries and gates) | 12 | Q8_0 | 401,080,320 | 212,336,640 | 188,743,680 | 68 |
| `attn_k`, `attn_v` | 24 | Q8_0 | 33,423,360 | 17,694,720 | 15,728,640 | 6 |
| `attn_output` | 12 | Q8_0 | 200,540,160 | 106,168,320 | 94,371,840 | 34 |
| indexer `q_proj`, `k_proj` | 24 | BF16 | 39,321,600 | 11,059,200 | 28,262,400 | 10 |
| mixers `hc_attn_down_inject`, `hc_attn_up` | 96 | Q8_0 | 336,322,560 | 178,053,120 | 158,269,440 | 57 |
| shared experts | 144 | Q8_0 | 250,675,200 | 132,710,400 | 117,964,800 | 43 |
| routers | 48 | F32 | 251,658,240 | bf16: 125,829,120 | 125,829,120 | 46 |
| output matrix | 1 | Q8_0 | 675,430,400 | 357,580,800 | 317,849,600 | 115 |
| all Q8_0 classes but the output matrix (`all4`) | 360 | | 3,427,983,360 | 1,814,814,720 | 1,613,168,640 | 583 |

- The fixed weights are 4,614,602,240 bytes, of which 4,112,814,080 are Q8_0: the classes
  above and 9 MB of `ssm_beta_alpha`, left alone (it sets the recurrence's decay and how
  much it writes, and is too small to matter). The rest is the routers (f32), the mixers
  before the MoE and at the output and the n-gram projections (IQ4_NL already, 0.20 GB),
  the indexer (bf16) and norms.
- A Q8_0 block of 32 weights is 34 bytes, a 4-bit block 18: 4 bits save 47%, not half.
  **Every Q8_0 tensor in 4 bits saves 1.93 GB (698 experts), not 2.3 GB (830).**
- At the 487 GB/s the engine's Q8_0 kernel reads (`results/qwen.md`), 100 MB less is 0.21
  ms: the two cheap tensors 1.9 ms, all four classes 3.3 ms, the output matrix 0.65 ms, the
  routers in bf16 0.26 ms. That assumes the IQ4_NL product kernel reads as many bytes a
  second as the Q8_0 one; the IQ4_NL expert kernel was measured at 390 GB/s, where it would
  be 1.4 ms for the two tensors. Not measured here.

## The routers: bf16 is the same weights

```
$L routers MFLASH
routers in bf16: 100.00% of the 62,914,560 weights the same to the bit, error 0.00e+00 of the energy
routers in f16: 99.97% of the 62,914,560 weights the same to the bit, error 5.33e-16 of the energy
routers in q8: 0.25% of the 62,914,560 weights the same to the bit, error 5.35e-05 of the energy
routers in q4: 3.89% of the 62,914,560 weights the same to the bit, error 1.07e-02 of the energy
```

The checkpoint is bf16 and the file widened the routers to f32. A bf16 router widened in
the kernel gives the same products, so nothing has to be judged: this was not "tried to
break", it is an identity of the stored bits. Q8_0 is not free: KL 1.9e-2 on Wikipedia
(0.44 of llama.cpp's rounding), 2.4% of picks changed, for 59 MB more than bf16.

## The forms: IQ4_NL, not Q4_0, and no table of its own

`$L sizes` after `prep`: how far each form moves the weights (share of their energy), per
class, quantizing the Q8_0 weights as llama.cpp b12675 does without an importance matrix
(`quantize_row_q4_0_ref`; `quantize_row_iq4_nl_impl`, 16 candidate scales a block):

| class | Q4_0 | IQ4_NL | IQ4_NL's codes with the 16 levels that fit the class best |
|---|---|---|---|
| `attn_qkv_gate` | 1.02e-2 | 7.20e-3 | 7.16e-3 |
| `ssm_out` | 8.87e-3 | 6.53e-3 | 6.50e-3 |
| attention | 9.50e-3 | 6.84e-3 | 6.81e-3 |
| mixers | 1.07e-2 | 7.43e-3 | 7.38e-3 |
| shared experts | 9.64e-3 | 6.91e-3 | 6.88e-3 |
| output matrix | 7.93e-3 | 6.06e-3 | 6.04e-3 |

| in the output (the three prompts, 150 positions) | Q4_0 | IQ4_NL |
|---|---|---|
| all four classes: KL; same top token | 4.6e-2; 139 of 150 | 3.4e-2; 142 of 150 |
| the output matrix alone | 1.07e-2; 142 | 5.4e-3; 145 |

- IQ4_NL: 30% less error in the weights, a quarter to a half less in the output, and
  the engine has its kernels (the experts, and the products of `hc_ffn_*`, which the file
  itself stores in IQ4_NL).
- **A fitted table has no reason**: with the codes and scales IQ4_NL chose, the 16 levels
  that fit a class best lower the error by 0.3 to 0.7% of itself. (One step of the fit, not
  the fit run to its end; a step that gains half a percent does not promise more.)

## The table

Stored output matrix unless the row says otherwise. Per text: KL; same top token; picks
changed (their weight). Commands below the table.

| variant | bytes a token less | VRAM freed (experts) | Wikipedia, 400 | code as text, 400 | the engine's own 250 |
|---|---|---|---|---|---|
| *llama.cpp's rounding (for scale)* | | | 0.044; 94.0%; 4.7% (2.9%) | 0.049; 92.2%; 8.1% (5.3%) | 0.0091; 95.2%; 4.8% (3.2%) |
| *never waiting (the engine's own check, `results/qwen.md`)* | | | | | 0.029; 92.8%; 6.4 to 6.9% stood in for |
| routers in bf16 | 125,829,120 | 126 MB (46) | exact | exact | exact |
| routers in Q8_0 | 184,811,520 | 185 MB (67) | 0.019; 95.2%; 2.4% (1.5%) | | |
| `attn_q` in IQ4_NL | 188,743,680 | 189 MB (68) | 0.032; 96.5%; 3.1% (1.9%) | | |
| `attn_qkv_gate` in IQ4_NL | 754,974,720 | 755 MB (273) | 0.073; 92.2%; 5.9% (3.7%) | | |
| **`attn_qkv_gate` and `attn_q`** | 943,718,400 | 944 MB (341) | 0.079; 92.8%; 6.0% (3.7%) | 0.068; 90.8%; 9.3% (6.1%) | 0.0093; 97.2%; 5.2% (3.4%) |
| shared experts | 117,964,800 | 118 MB (43) | 0.043; 95.0%; 4.4% (2.8%) | | |
| `ssm_out` | 283,115,520 | 283 MB (102) | 0.116; 92.2%; 6.8% (4.2%) | | |
| linear attention (`attn_qkv_gate`, `ssm_out`) | 1,038,090,240 | 1,038 MB (375) | 0.142; 91.0%; 7.7% (4.7%) | 0.078; 89.8%; 11.3% (7.5%) | 0.016; 95.6%; 6.9% (4.5%) |
| attention (`attn_q`, `_k`, `_v`, `_output`) | 298,844,160 | 299 MB (108) | 0.155; 90.0%; 7.6% (4.7%) | | |
| mixers (`hc_attn_*`) | 158,269,440 | 158 MB (57) | 0.137; 91.0%; 8.8% (5.6%) | | |
| all four classes (`all4`) | 1,613,168,640 | 1,613 MB (583) | 0.267; 88.0%; 12.1% (7.8%) | 0.160; 86.5%; 16.2% (11.1%) | 0.058; 89.6%; 11.5% (7.9%) |
| the output matrix in IQ4_NL, layers exact | 317,849,600 | 318 MB (115) | 0.0038; 99.8%; none | 0.011; 92.2%; none | 0.0085; 92.0%; none |
| all four classes and the output matrix | 1,931,018,240 | 1,931 MB (698) | 0.273; 87.5% | 0.171; 84.8% | 0.070; 86.5% |
| experts in 3 bits but VRAM's 2,700 (a) | RAM holds 9,260 for 7,201 | none | 0.093; 93.8%; 5.5% (3.5%); 72% of picks as stored | 0.106; 86.2%; 11.9% (8.0%); 7% as stored | 0.027; 94.0%; 7.4% (4.9%); 24% as stored |
| all experts in 3 bits (b) | | (no GPU kernel) | 0.200; 91.0%; 8.8% (5.5%) | 0.092; 89.2%; 12.1% (8.1%) | 0.030; 93.2%; 8.2% (5.5%) |
| all four classes and (a) | | | 0.286; 87.8%; 12.3% (7.9%) | | |

```
$L run MFLASH C/qwen-long/wiki-2150-tokens.json C/qwen-lossy/wiki400 100 --tokens 400 --out iq4 lin=iq4 all4=iq4 exp=l8ram exp=l8 all4=iq4,exp=l8ram        (4 jobs)
$L run MFLASH C/qwen-long/wiki-2150-tokens.json C/qwen-lossy/wiki400 100 --tokens 400 like-llama-cpu qkv=iq4 ssmout=iq4 attn=iq4 hc=iq4 shexp=iq4 router=q8 attnq=iq4 qkv=iq4,attnq=iq4        (5 jobs)
$L run MFLASH C/qwen-lossy/code400-tokens.json C/qwen-lossy/code400 100 --out iq4 like-llama-cpu lin=iq4 qkv=iq4,attnq=iq4 all4=iq4 exp=l8ram exp=l8         (6 jobs)
$L run MFLASH C/qwen-lossy/prose250-tokens.json C/qwen-lossy/prose250 100 --out iq4 like-llama-cpu qkv=iq4,attnq=iq4 lin=iq4 all4=iq4 exp=l8ram exp=l8      (5 jobs)
$L report C/qwen-lossy/wiki400        $L report C/qwen-lossy/code400        $L report C/qwen-lossy/prose250@45
```

The same variants on the three prompts together (150 positions), where everything looks
cheap; the first number is KL, in brackets its multiple of llama.cpp's rounding (9.7e-3,
148 of 150):

| variant | KL | same top token | flips at a lead over 0.3 |
|---|---|---|---|
| routers in Q8_0 | 5.2e-3 (0.5) | 149 | 0 |
| `attn_q` | 7.2e-3 (0.7) | 147 | 2 |
| `hc_attn_down_inject` (80 MB) | 7.1e-3 (0.7) | 149 | 1 |
| shared experts | 1.05e-2 (1.1) | 146 | 2 |
| `attn_qkv_gate` | 1.32e-2 (1.4) | 146 | 2 |
| `attn_output` (94 MB) | 1.66e-2 (1.7) | 148 | 1 |
| `ssm_out` | 2.42e-2 (2.5) | 145 | 3 |
| `hc_attn_up` (79 MB) | 2.46e-2 (2.5) | 142 | 4 |
| linear attention | 2.40e-2 (2.5) | 144 | 4 |
| all four classes | 3.44e-2 (3.6) | 142 | 3 |
| experts in 3 bits but VRAM's (13 to 40% of picks as stored) | 2.05e-2 (2.1) | 146 | 1 |
| all experts in 3 bits | 4.05e-2 (4.2) | 143 | 3 |
| the output matrix in IQ4_NL | 5.4e-3 (0.6) | 145 | 1 |

```
$L run MFLASH C/qwen-ref/TEXT-tokens.json C/qwen-lossy/TEXT 100 --out iq4,q4 lin=iq4 attn=iq4 hc=iq4 shexp=iq4 lin=iq4,attn=iq4 all4=iq4 all4=q4 router=q8 exp=l8 exp=l8ram      (TEXT: prose, code, qa; 2 to 3 jobs each)
$L run MFLASH C/qwen-ref/TEXT-tokens.json C/qwen-lossy/TEXT 100 qkv=iq4 ssmout=iq4 attnq=iq4 attnout=iq4 hcdown=iq4 hcup=iq4       (prose also: lin=q4, and qkv=iq4,attnq=iq4)
$L adopt C/qwen-ref/TEXT-like-cpu C/qwen-lossy/TEXT like-llama-cpu
$L report C/qwen-lossy/prose C/qwen-lossy/code C/qwen-lossy/qa
```

What the tables say about the fixed weights:

- **Per byte, the projections into a block are cheap and what writes into the stream is
  dear.** KL on Wikipedia per GB saved: `attn_qkv_gate` and `attn_q` 0.08; the shared
  experts 0.36; `ssm_out` 0.41; the whole attention 0.52 (its 110 MB of `attn_output`, `_k`
  and `_v` cost four times what the 189 MB of `attn_q` cost); the mixers 0.87. On the
  prompts the two tensors are again the cheapest per byte and the mixers the dearest.
- **The damage does not add up, it saturates**: the four classes one by one sum to KL 0.48
  on Wikipedia and give 0.27 together; adding the 3-bit experts to them adds 0.02.
- In top tokens: with the two cheap tensors the engine would agree with the exact model at
  92.8% (Wikipedia), 90.8% (code) and 97.2% (its own text), where llama.cpp agrees at
  94.0%, 92.2% and 95.2% and never waiting at 92.8% on the last.

## Does an error in the recurrent layers build up? Not over 400 tokens

`$L report` prints every long text by quarter. KL of the linear attention in IQ4_NL
(`lin=iq4`), and of llama.cpp's rounding beside it:

| quarter of the text | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Wikipedia: linear attention in IQ4_NL | 0.092 | 0.066 | 0.269 | 0.140 |
| Wikipedia: llama.cpp's rounding | 0.032 | 0.014 | 0.070 | 0.060 |
| Wikipedia, last residual off: IQ4_NL; rounding | 0.26; 0.14 | 0.24; 0.13 | 0.33; 0.22 | 0.33; 0.20 |
| code: linear attention in IQ4_NL | 0.174 | 0.071 | 0.041 | 0.024 |
| code: llama.cpp's rounding | 0.102 | 0.049 | 0.032 | 0.012 |
| the engine's own text: linear attention in IQ4_NL | 0.035 | 0.012 | 0.008 | 0.011 |
| the engine's own text: llama.cpp's rounding | 0.019 | 0.007 | 0.004 | 0.006 |

- The distance follows the text (what the model is unsure of), as the rounding's does. On
  code and on the engine's own text it falls as the context grows.
- The classes without a state behave the same: on Wikipedia the attention in IQ4_NL moves
  the last residual by 0.22, 0.23, 0.34, 0.36 over the quarters and the mixers by 0.26,
  0.25, 0.33, 0.34, where the linear attention moves it by 0.26, 0.24, 0.33, 0.33.
- On the engine's own text the IQ4_NL residual falls more slowly than the rounding's (1.7
  times it in the first quarter, 2.3 in the last). Not tested: more than 400 tokens.

## The output matrix: the smallest KL, the most flips

It is the one class the 48 layers do not amplify: KL 3.8e-3 on Wikipedia, 1.1e-2 on code,
8.5e-3 on the engine's own text, 5.4e-3 on the prompts, whatever the text. But its error
falls on each token's score by itself, and wherever two tokens are close it decides:

| the output matrix in IQ4_NL, layers exact | top token flipped | of them at a lead over 0.3 |
|---|---|---|
| Wikipedia, 400 | 1 | 0 |
| code as text, 400 | 31 | 4 |
| the engine's own 250 | 20 | 6 |
| the three prompts, 150 | 5 | 1 |

On the engine's own text that is 8% of positions, as many as never waiting flips (7.2%),
for a third of its KL. The two cheap tensors flip 7 positions there, none at a lead over
0.3. So the output matrix in 4 bits alone is a lossy mode of its own kind: nearly the right
distribution, another greedy text.

## The experts in 3 bits

The table: `$L table MFLASH` writes `C/qwen-lossy/levels8-qwen.bin` (9,220 bytes: u32 48, then
f32 [48 layers][gate, up, down][16 codes], the format `--small-ram` reads) and
`C/qwen-lossy/expert-check-levels8-qwen.bin` (20,488 bytes: layer 5, expert 7, its input and
its output in 8 levels).

- **What had to change in `lab/lossy.py`: nothing in the file.** Its `table` is tied to
  gpt-oss at every step (the `GptOss` reader, 17-byte MXFP4 blocks with an exponent byte,
  15 distinct values with two zeros, a layer's experts on the GPU, biases and gpt-oss's
  clamped activation for the check). `lab/qwen4_lossy.py table` takes its `levels_dp` as it
  is (the best 8 levels for a set of weighted values) and does the rest for IQ4_NL: 18-byte
  blocks, an f16 scale that may be negative, 16 distinct values, each code weighed by the
  squared scales of its blocks, no biases. One shortcut: the weights are counted on every
  32nd expert of a layer (16 of 512), not on all; fitted on 16 other experts the levels
  move by at most 0.23 where the codes run from -127 to 113 (layers 0, 23, 47).
- The 8 levels are IQ4_NL's 16 taken in pairs: for a gate matrix -119.8, -72.0, -41.1,
  -15.7, 6.8, 30.9, 59.6, 97.8. They move the weights by 2.06% of their energy (for scale:
  IQ4_NL moves the fixed tensors' 8-bit weights by 0.7%), and that expert's output by 0.21
  of its largest value.
- **The engine computes it** (main's executable, read only, one rig job):

```
$MAIN/engine/target/release/keyhole-engine.exe check MFLASH C/qwen-lossy/expert-check-levels8-qwen.bin --small-ram C/qwen-lossy/levels8-qwen.bin
layer 5 expert 7: largest difference from the reference 6.59e-7 of the largest output
... the same without --small-ram:
layer 5 expert 7: largest difference from the reference 2.25e-1 of the largest output        (and it fails, as it should)
```

What it costs, rows (a) and (b) of the table. (a) takes VRAM's experts from
`lab/qtiers.py`'s `start()` on `C/qwen-engine/warm-wiki-1200.bin` with 2,700 experts in VRAM;
every other pick is computed in 3 bits, as the engine would compute what comes from RAM or
arrives from the SSD.

- How much of a text VRAM serves decides (a): 72% of the picks on Wikipedia (the warm-up's
  own article), 24% on the engine's prose, 7% on code. The engine after a prompt's moves
  serves 54 to 67% from VRAM, so its case lies between the first two columns.
- **On the tokens never waiting was judged on, (a) is where never waiting is**: KL 2.7e-2
  and the same top token at 94.0%, for 2.9e-2 and 92.8%. With every expert in 3 bits 3.0e-2
  and 93.2%. On Wikipedia with 72% as stored: twice llama.cpp's rounding (0.093 for 0.044).

## Sparse attention and the indexer

The indexer does nothing below 2,051 positions, so its projections were tried with the
lab's trick: a budget of 8 positions on the 49-token question-and-answer prompt, where two
blocks of eleven are attended to (a much harder choice than 512 blocks of many).

```
$L prep MFLASH 100 idx
$L run MFLASH C/qwen-ref/qa-k8-tokens.json C/qwen-lossy/qa-k8 100 --top-k 8 idx=iq4 attn=iq4 attnq=iq4 attn=iq4,idx=iq4
$L adopt C/qwen-ref/qa-k8-like-cpu C/qwen-lossy/qa-k8 like-llama-cpu        $L report C/qwen-lossy/qa-k8
```

| budget of 8 positions, 49 tokens | KL | same top token | picks changed |
|---|---|---|---|
| llama.cpp's rounding | 0.103 | 44 of 49 | 7.4% |
| the indexer's projections in IQ4_NL (28 MB less) | 0.049 | 47 | 6.5% |
| `attn_q` in IQ4_NL | 0.046 | 46 | 6.0% |
| the attention's four projections in IQ4_NL | 0.112 | 42 | 9.4% |

The attention in 4 bits is no worse off for being sparse (1.1 times the rounding here, 1.4
times with dense attention on the same prompt). The indexer's projections cost as much as
`attn_q` for a seventh of its bytes: leave them in bf16.

## Recommendation

1. **Routers in bf16: do it.** 126 MB and 0.26 ms a token, 46 experts' room, exact. The
   only row here that needs no judgment.
2. **If the fixed weights go to 4 bits, then `attn_qkv_gate` and `attn_q`, in IQ4_NL, and
   nothing else of the stream**: 944 MB (49% of what 4 bits can save), 1.9 ms, 341 experts'
   room, behind a flag as never waiting is. On the engine's own text it is as far from
   exact as llama.cpp's rounding and a third as far as never waiting; on text the model did
   not write, 1.4 to 1.8 times llama.cpp's rounding. Beside today's never-waiting token (31
   to 35 ms) it is worth about 6%. The copies exist: `C/qwen-lossy/iq4/blk.N.attn_qkv_gate.weight.bin`
   and `blk.N.attn_q.weight.bin` are the tensors in the file's own IQ4_NL layout (1.06 GB),
   so an engine build needs no quantizer, only to read them; the lab's pass with the same
   bytes (`qkv=iq4,attnq=iq4`) is its reference.
3. **The output matrix: in two steps or not at all.** A 4-bit copy alone keeps the
   distribution (KL under 1.1e-2) and changes 8% of greedy tokens. With the exact scores of
   the few best candidates from the Q8_0 rows (2,720 bytes each; in RAM, the scores come
   back to the CPU anyway) the top token is exact, VRAM gains 318 MB and the GPU 0.65 ms,
   and RAM gives 675 MB (the room of 244 experts there). How many candidates make it exact
   was not measured (my passes kept the KL and the top token, not the largest error of a
   score).
4. **3-bit experts in RAM: not worth building for this model now.** The store, the kernels
   and the table are there and `engine check` passes; what is missing is the flag on this
   model's path. But it is as far from exact as never waiting (2.7e-2 for 2.9e-2 on the
   same tokens) for half of what never waiting saves (the SSD's share 6.1% to 3.3%, where
   never waiting waits for 2 ms of 20). Under never waiting it saves no time (the SSD's
   part is 2 ms already; on gpt-oss a 3-bit expert was computed no faster on the CPU) and
   would trade stand-ins (6.8% of picks to about half) for 3-bit noise that alone is as
   large as all of never waiting's distance (with 24% of the picks in VRAM; the engine's 54
   to 67% would make it smaller, not measured). Twenty-four GB of RAM did the same for the
   stand-ins at no cost (4.8%). This is arithmetic on the lab's distances, not a
   measurement of the two together. The one case for it: exact routing wanted, an SSD too
   slow to wait for, and never waiting refused. One engine run settles it on the same tokens
   (`run ... --follow C/qwen-engine/exact-prose-250.bin --small-ram C/qwen-lossy/levels8-qwen.bin`
   once the flag is wired).
5. **Judge any lossy mode on text of at least a few hundred tokens**, and beside llama.cpp's
   rounding on the same tokens. The prose and code prompts of 46 and 55 tokens understate
   every distance here by a factor of 40 or more.

What I would not do:

- **All fixed weights in 4 bits.** KL 0.27 and 88% on Wikipedia, 0.058 and 89.6% on the
  engine's own text: six times llama.cpp's rounding, twice never waiting, and 70% of that
  damage is bought with the last 41% of the bytes.
- **`ssm_out`, `attn_output`, the mixers `hc_attn_*`, the shared experts in 4 bits**: 0.36
  to 0.87 KL per GB on Wikipedia where the two cheap tensors cost 0.08.
- **Q4_0** (four tenths more error in the weights, a third more in the output, no product
  kernel) or **a table of levels per class** (half a percent).
- **Routers below bf16.** Q8_0 saves 59 MB more and is a lossy mode.
- **The indexer's projections in 4 bits**: 28 MB.
- **All experts in 3 bits**, VRAM's too: no GPU kernel exists, and it is further from exact
  than RAM alone.

## What contradicts the estimates this study began from

- **"Four bits would halve it and free 2 GB (740 experts)" (an earlier list, item 7); "2.3 GB,
  830 experts" (another).** Only 4.11 of the 4.61 GB are Q8_0, and 4 bits save 47% of them: 1.93 GB,
  698 experts, 4.0 ms at most. What can be had at a cost near llama.cpp's rounding is
  0.94 GB, 341 experts, 1.9 ms; with the routers in bf16 and the output matrix in two
  steps, 1.39 GB, 502 experts, 2.85 ms.
- **The last row of "Where the combinations lead" (47.7 and 57.2 tok/s with the fixed
  weights in 4 bits)** assumes all of it. With the 2.85 ms and 502 experts above, the row
  before it (38.3 and 44.2) becomes about 43 and 51 by the same arithmetic (26.1 and 22.6
  ms less 2.85, the experts' room not counted). Arithmetic on that table's numbers, not a
  measurement.
- **"The recurrent layers feed their own state and may not forgive it" (idea 7).** They
  forgive as the others do: no growth over 400 tokens, and their large projection is the
  cheapest tensor of the stream per byte. What does not forgive is whatever writes into the
  stream, recurrent or not.
- **"The routers in 16 or 8 bits" (idea 8).** bf16 is not a trade: it is the same weights.
  Eight bits is a trade and not worth 59 MB.
- **"The output matrix in two steps ... exact top tokens" (idea 9)** stands, and is needed:
  the 4-bit copy alone flips 8% of greedy tokens on the model's own text.
- **"RAM in 3 bits ... to be judged on tasks" (idea 4).** By distance it is never waiting
  again, for half the gain; see the recommendation.
- **llama.cpp's "4e-4 to 3e-2 a position" (an earlier estimate)** is from three short prompts.
  On 400 tokens it is 4.4e-2 and 4.9e-2, with another top token at 6 and 8% of positions.

## To repeat

One rig job each (the first is short, the second took 65 s and gave the same row twice
here, in `C/qwen-lossy/prose` and in `C/qwen-lossy/repeat`):

```
bash $MAIN/rig.sh NAME 60 $PYCPU -I lab/qwen4_lossy.py routers MFLASH
    routers in bf16: 100.00% of the 62,914,560 weights the same to the bit, error 0.00e+00 of the energy
bash $MAIN/rig.sh NAME 120 $PYCPU -I lab/qwen4_lossy.py run MFLASH C/qwen-ref/prose-tokens.json NEW_DIR 100 qkv=iq4,attnq=iq4
$PYCPU -I lab/qwen4_lossy.py report NEW_DIR
    qkv=iq4,attnq=iq4   stored   46   1.41e-03   1.94e-02   45/46   97.8%   0   5.17%   3.19%   1.24e-01
```

The 3-bit row the same way (`... NEW_DIR 100 exp=l8ram`: 4.66e-03, 45/46, 7.10%, 4.48%,
39.5% of picks as stored; with thirteen variants here, not timed alone). The rows the
recommendation stands on are on 250 to 400 tokens and do not fit one job with their exact
pass: beside the stored exact pass a variant alone takes about 150 s (my estimate from the
passes here, not timed). Its name must be new, and the order of a variant's classes is part
of its name:

```
$L run MFLASH C/qwen-lossy/prose250-tokens.json C/qwen-lossy/prose250 100 attnq=iq4,qkv=iq4        (twice), then: $L report C/qwen-lossy/prose250@45
    expected, as qkv=iq4,attnq=iq4:   stored   251   9.27e-03   1.97e-01   244/251   97.2%   0   5.17%   3.37%   1.07e-01
```

## Not done, not checked

- No task has been answered with any of this: distances, not answers.
- Nothing past 400 tokens; the indexer only with a budget of 8 positions on 49 tokens.
- Never waiting is not in the lab: its row is the engine's own check, on the same tokens
  as the last column. Never waiting together with a 4-bit set or with 3-bit RAM was not
  measured; the one stacking measured (all four classes and 3-bit RAM) adds little.
- The speed of an IQ4_NL product kernel on these shapes; the candidates the two-step output
  needs; the time to make the 4-bit copies in the engine (the lab's quantizer does 19 M
  weights a second on 16 threads: 105 s for the two tensors, so read the copies).
- An importance matrix (llama.cpp's way to weigh each weight's error by its input) would
  lower what IQ4_NL costs the output; not tried, it needs activation statistics.
- A check file for `engine verify` in a 4-bit mode: my passes keep the residual and the
  picks, not each layer's mixer and MoE inputs that `lab/qwen4.py model-check` writes.
- The screen by kind of tensor (`attn_q`, `attn_output`, the mixers' halves) ran on the
  three prompts and, for `attn_q` and `attn_qkv_gate`, on Wikipedia; not on the code text.
- For (a) the hot set is fixed as `start()` leaves it; the engine's moves are not modelled.
- `C/qwen-lossy/` is 3.9 GB: `iq4/` 2.1 GB (the copies), the passes of each text (their
  exact pass with its logits: `wiki400`, `code400` and `prose250` are there for any other
  mode to be compared on), the table and its check.

## Since then, in the engine (2026-11-26)

The record is `results/qwen-kernels.md`, "The third pass".

- **Recommendation 2 is built behind `KEYHOLE_IQ4=C/qwen-lossy/iq4`, off by default.** The
  engine reads the two tensors' copies and gives this study's row back on the prose reply
  (KL 9.0e-3, the same most likely token at 97.2%; here 9.3e-3 and 97.2%). On the code reply
  the engine wrote it costs more than this study's one engine text said: KL 2.7e-2 and 96.8%,
  where never waiting itself is 1.5e-2. The 1.9 ms show as 1.45: the IQ4_NL product reads
  fewer bytes a second than the Q8_0 one, as "What the bytes are" allowed for.
- **Recommendation 3 was measured and not built** (`lab/qwen4_outrows.py`): for what the
  sampler can draw to be exact, a 4-bit score's largest error (2.6 logits) is far above the
  gaps between the 20 best, so only a rule with a measured bound on the error does it, at 80
  to 430 stored rows a token, for about 0.75 ms.

## Closer to exact: which layers get the 4-bit copy (2026-11-26, the night)

A study of 13 rig jobs. Nothing here has
been repeated. The question: on the code reply `KEYHOLE_IQ4`'s set is further
from exact than never waiting itself (KL 2.87e-2 with `KEYHOLE_KV16`, for 1.5e-2). Is
there a set at or under 1.5e-2 there, no worse on the prose reply, that keeps two thirds
of what today's saves? Two things were tried: which layers get a copy, and how a copy is
rounded. Outputs are in `results/cache/qwen-finer/` (not shipped) (a* the
rounding, b* the plans' distances, c* the speed, d* the gate; `run.sh` holds the engine
runs). **Every number is one run.**

**In short:**
- **The code reply's distance sits in the first layers' `attn_qkv_gate`.** With the copies of
  layers 0 to 10 left out (9 tensors, a fifth of the bytes) the KL is 1.85e-2 for 2.87e-2.
  A third of the bytes left out at the other end (layers 28 to 46) gives 2.50e-2, and all
  of `attn_q` left out gives 2.70e-2.
- **Past those nine it is a plateau, and one point of it is under the bar.** With 9, 12, 15
  and 18 of the first `attn_qkv_gate` left out the code reply is at 1.85e-2, 1.80e-2,
  1.37e-2 and 1.80e-2: no order, and the point under 1.5e-2 has both its neighbours over
  it. One text of 249 positions does not tell these four apart.
- **The set chosen is that point: `attn_q` of every layer and `attn_qkv_gate` of layers 20 to
  46**, `C/qwen-lossy/iq4-finer`: 629 MB a token less (two thirds of today's 944 exactly),
  code 1.37e-2, prose 7.48e-3 (today's 9.17e-3). It meets the bar as measured. What the
  measurements carry without luck is less: leaving the first layers' `attn_qkv_gate` in
  Q8_0 takes the code reply from 2.9e-2 to between 1.4e-2 and 1.9e-2, never waiting's own
  1.5e-2 being inside that band.
- **What it keeps of the speed**: 3,800 experts in VRAM where today's set has 3,912 and no
  set 3,570; the layers up to their picks take 8.92 ms where today's set takes 8.43 and no
  set 9.97. Two thirds of each. It wrote the code reply at 46.8 and 47.3 tok/s; today's
  set in the same job wrote 44.5 while waiting 2.4 ms a token for reads where the chosen
  set waited 1.0 and 1.2, so these runs do not rank the two sets.
- **Rounding against the tensor's input gains a fifth at best, in the lab, and no copy was
  made that way.** GPTQ on 615 recorded positions moves the output 21% and 24% less than
  `prep`'s copy on text it was not fitted on (two tensors); the diagonal alone, which is
  llama.cpp's importance matrix, 10% and 12% less. With less shrinking it is twelve times
  better on its own text and worse than `prep`'s copy on other text.
- **The engine takes a plan by layer** (a branch of that day): a layer whose copy
  `KEYHOLE_IQ4`'s directory does not hold keeps the file's Q8_0. With the switch off:
  `verify --still` f6619eb5c28cdb77, 75 of 75 tests.

### The plans

`KEYHOLE_IQ4=DIR` reads `DIR/blk.N.attn_qkv_gate.weight.bin` (the 36 layers of linear
attention) and `DIR/blk.N.attn_q.weight.bin` (the 12 of attention, every fourth layer from
3). A plan is a directory with some of `C/qwen-lossy/iq4`'s copies (`lab/qwen4_finer.py
plan`, no model, a second or two); the engine says how many it found ("attn_qkv_gate or
attn_q in IQ4_NL in 33 of 48 layers") and refuses a directory with none. An `attn_qkv_gate`
copy is 20,971,520 bytes a token less than its Q8_0, an `attn_q` copy 15,728,640.

The distance is the third pass's: exact routing, the hot set pinned, the kept exact reply
followed for 250 tokens, with both switches as `qwen-lean` sets them. The same most likely
token of 249 positions, and the mean KL:

| in IQ4_NL | tensors | bytes a token less | of today's | code reply | prose reply |
|---|---|---|---|---|---|
| every layer's copy (today's set; another study's run) | 48 | 943,718,400 | 100% | 241, 2.87e-2 | 245, 9.17e-3 |
| `attn_qkv_gate` of every layer, no `attn_q` | 36 | 754,974,720 | 80% | 244, 2.70e-2 | 240, 7.33e-3 |
| `attn_q`, and `attn_qkv_gate` from layer 12 | 39 | 754,974,720 | 80% | 244, 1.85e-2 | 240, 9.26e-3 |
| `attn_q`, and `attn_qkv_gate` from layer 16 | 36 | 692,060,160 | 73% | 241, 1.80e-2 | 239, 9.03e-3 |
| **`attn_q`, and `attn_qkv_gate` from layer 20** (`iq4-finer`) | 33 | 629,145,600 | 67% | 241, 1.37e-2 | 241, 7.48e-3 |
| `attn_q`, and `attn_qkv_gate` from layer 24 | 30 | 566,231,040 | 60% | 240, 1.80e-2 | 240, 7.26e-3 |
| `attn_q`, and `attn_qkv_gate` up to layer 26 | 33 | 629,145,600 | 67% | 243, 2.50e-2 | 239, 8.53e-3 |
| for scale: never waiting itself, the same bits | | | | 240 to 244, 1.5e-2 | 233, 2.7e-2 |

(`b1-qkv.txt`, `b4-back9.txt`, `b5-back12.txt`, `b2-late.txt`, `b6-back18.txt`,
`b3-early.txt`; the first row is `a5-cost-both.txt` of `results/cache/qwen-lean`.)

- **On code the first layers' copies are the dear ones.** The nine `attn_qkv_gate` of
  layers 0 to 10 carry 1.0e-2 of the 2.87e-2 for 189 MB; the fifteen of layers 28 to 46
  0.4e-2 for 315 MB; the twelve `attn_q` 0.2e-2 for 189 MB. A byte of an early
  `attn_qkv_gate` costs four to six times a byte of a late one or of `attn_q`. So `attn_q`
  stays in 4 bits, against what this study's per-class row on Wikipedia suggested (0.032
  alone for a fifth of the bytes): there too it added only 0.006 to `attn_qkv_gate`'s
  0.073.
- **Past nine tensors the rows do not order**: 1.85e-2, 1.80e-2, 1.37e-2, 1.80e-2 for 9,
  12, 15 and 18 left out, where each row leaves out all that the row before it does. Rows
  that are nearly the same variant differ by 15% in this study ("How it was measured");
  here two of them differ by 24%. So the three rows over the bar and the one under it are
  one plateau as far as this text can tell, and the two bands, 2.5e-2 to 2.9e-2 without
  the first layers left out and 1.4e-2 to 1.9e-2 with, are the finding.
- **What is left on the plateau, by arithmetic on the rows above** (they need not add up):
  `KEYHOLE_KV16` alone is 0.5e-2 (the third pass), `attn_q` 0.2e-2, the last fifteen
  `attn_qkv_gate` 0.4e-2: about 1.1e-2 before the layers between. More tensors left out
  cannot go under that while the rest stays.
- **Prose shows no order**: every plan is between 7.3e-3 and 9.3e-3, today's set among
  them, and the count moves between 239 and 245 with nothing to say which way. On prose
  the two tensors were never dear (a third of never waiting).
- **The count on code** is 240 to 244 for every plan, today's set included, and never
  waiting's own is 240 to 244: it does not tell these sets apart.
- `KEYHOLE_KV16` is in every row (alone: 5.2e-3 on code, 3.7e-3 on prose, the third pass).
  No plan was measured without it.

### What the chosen set keeps

The launcher's flags, the code prompt of 1,354 tokens and 200 written tokens, never
waiting, both switches (`c1-speed.txt`). The chosen set twice, because a job stopped while
it waited for the rig ran after all; today's set last, in the second job:

| | no set (the records) | `iq4-finer` | `iq4-finer` again | today's set, same job |
|---|---|---|---|---|
| layers with a copy | 0 | 33 | 33 | 48 |
| experts in VRAM | 3,570 | 3,800 | 3,800 | 3,912 |
| written, tok/s | 42 to 44 | 46.76 | 47.27 | 44.52 |
| written picks from VRAM | | 77.4% | 77.4% | 76.4% |
| picks stood in for | | 4.0% | 4.0% | 4.4% |
| the prompt, tok/s | | 102.8 | 106.1 | 104.3 |
| GPU's clock, ms a token: the layers up to their picks | 9.97 (the third pass) | 8.92 | 8.91 | 8.43 |
| idle until the CPU's sums | | 7.08 | 6.87 | 8.69 |
| a token on the GPU's clock | | 20.41 | 20.20 | 21.50 |
| CPU's clock: waiting for reads | | 0.97 | 1.17 | 2.43 |

- **Two thirds, by the parts that repeat**: 230 of today's 342 more experts in VRAM, and
  1.05 of today's 1.54 ms off the layers up to their picks (the 9.97 is from another hour;
  the GPU's clock repeats to 0.2 ms).
- **The tok/s of these three runs does not rank the sets**: today's set waited 2.4 ms a
  token for reads where the chosen set waited 1.0 and 1.2, and the records have it at 47 to
  51. By the parts that repeat the chosen set is half a millisecond of the GPU's read and
  112 experts in VRAM behind today's: a third of what `KEYHOLE_IQ4` gives, which the third
  pass has at 2 to 4 tok/s.

### Rounding against the tensor's input: a fifth, not built

`prep` rounds each block to the IQ4_NL form nearest to the weights. What the model feels is
the tensor's output, and its input (the first mixer's output, which `lab/qwen4.py run`
keeps for every layer) is even across its 2,560 dimensions and not across directions: on
the three short prompts' 150 positions the 32 largest dimensions hold 7 to 18% of its
energy, its mean alone 20 to 33%, its 16 largest directions 51 to 63%
(`lab/qwen4_finer.py look`, no rig). A diagonal of second moments (llama.cpp's importance
matrix) sees the first; GPTQ, which hands each column's rounding error on to the columns
not yet rounded, sees the second (`docs/prior-art.md`, "Rounding a tensor against what its
input is").

`lab/qwen4_finer.py pilot` is GPTQ on the IQ4_NL grid: a block of 32 is its group, a
block's scale is found by llama.cpp's search under GPTQ's costs, and the second moments'
off-diagonal is scaled by 1 minus a shrink (1: the diagonal alone). The inputs are the
lab's exact pass over 900 tokens of `C/qwen-keep`'s texts (the chat's head and a tool
result, store.rs, sim.py, qwen4exp.md, WikiText; no text a mode is judged on), two rig
jobs. A tensor is fitted on 615 of the positions and judged on the 285 of store.rs and
WikiText and on the short prompts' 150. How far the copy moves the tensor's output, as a
share of the output's energy (`a1-pilot.txt`; one job, cut off by its limit in the second
tensor):

| layer 24's `attn_qkv_gate` | on the text fitted on | held-out text | the short prompts | the weights moved |
|---|---|---|---|---|
| `prep`'s copy | 9.16e-4 | 7.67e-4 | 7.38e-4 | 7.41e-3 |
| the diagonal alone | 8.29e-4 | 6.91e-4 | 6.64e-4 | 7.08e-3 |
| shrink 0.5 | 1.89e-4 | 6.04e-4 | 6.07e-4 | 8.10e-3 |
| shrink 0.25 | 1.20e-4 | 6.74e-4 | 6.76e-4 | 9.21e-3 |
| shrink 0.1 | 8.84e-5 | 7.74e-4 | 7.76e-4 | 1.07e-2 |
| shrink 0.03 | 7.48e-5 | 9.15e-4 | 9.17e-4 | 1.28e-2 |
| shrink 0.5, fitted on half the positions (304) | | 6.20e-4 | 6.13e-4 | 8.02e-3 |

| layer 27's `attn_q` | on the text fitted on | held-out text | the short prompts | the weights moved |
|---|---|---|---|---|
| `prep`'s copy | 7.92e-4 | 6.67e-4 | 5.97e-4 | 6.75e-3 |
| the diagonal alone | 6.79e-4 | 5.86e-4 | 4.90e-4 | 6.52e-3 |
| shrink 0.5 | 1.51e-4 | 5.07e-4 | 4.38e-4 | 7.39e-3 |
| shrink 0.25 | 9.60e-5 | 5.62e-4 | 4.88e-4 | 8.38e-3 |

- **A fifth on other text** (21% and 24% at a shrink of 0.5; 18% and 27% on the short
  prompts), a tenth from the diagonal alone (10% and 12%).
- **What it learns beyond that does not carry over.** With little shrinking the text fitted
  on is moved twelve times less and other text more than by `prep`'s copy. Half the
  positions give 6.20e-4 where all give 6.04e-4: more text of this size would change
  little. GPTQ's own calibration is 262,144 positions, 290 times these; the lab's pass
  costs two rig jobs for 900.
- **Why it was not built into a set**: a fifth of the output's error is at best a fifth of
  a KL, the plan above halves it, and one engine run cannot tell a fifth (rows that are
  nearly the same variant differ by 15%). The tool writes no copy.
- A tensor's output moves ten times less than its weights (7.7e-4 for 7.4e-3 of the
  energy): the strong directions carry the output, and rounding errors do not line up
  with them. The 0.70% of "The forms" is the weights' figure.

### The chosen set, to wire

- The directory: `C/qwen-lossy/iq4-finer` (33 files of 707,788,800 bytes, which read 629 MB
  a token less than the file's Q8_0; `iq4` is untouched).
- The environment: `KEYHOLE_IQ4=results/cache/qwen-lossy/iq4-finer KEYHOLE_KV16=1`, as
  `qwen-lean` sets its own. Wired since (main ee47d25): the engine takes a set by layer
  (a layer without its copy keeps the file's Q8_0), and `chat.sh` gives `qwen-lean` this set
  and checks for `blk.3.attn_q.weight.bin`, which every plan measured here holds.
- The load line: `KEYHOLE_IQ4: attn_qkv_gate or attn_q in IQ4_NL in 33 of 48 layers, from
  .../iq4-finer`, then `loaded in ... s: 3800 experts in VRAM`.
- **The next dearer point** (more bytes): 12 tensors left out, 692 MB, 73%: 1.80e-2 on
  code, over the bar. **The next cheaper**: 18 left out, 566 MB, 60%: 1.80e-2 too, prose
  7.26e-3. Between the chosen set and the 80% one (9 left out, 1.85e-2) lie 45 experts in
  VRAM and 0.2 ms of the GPU's read: if the plateau is one level, as it looks, the 80% set
  is the same distance for that much more.

### To repeat

```
L="$PYCPU -I lab/qwen4_finer.py"
$L plan iq4-finer iq4 0-47 attn_q.          $L plan iq4-finer iq4 20-47 attn_qkv_gate        (no rig: the chosen set from prep's copies)
$L plan finer/plans/back12 iq4 0-47 attn_q. $L plan finer/plans/back12 iq4 16-47 attn_qkv_gate   (likewise 12-47: back9, 24-47: back18;
                                                                                                 0-27: early; 0-47 attn_qkv_gate alone: qkv)
one rig job a set, some 80 s, E the branch's engine, DIR under C/qwen-lossy:
KEYHOLE_IQ4=$C/qwen-lossy/DIR KEYHOLE_KV16=1 $E run $MFLASH $WARMQ $C/qwen-engine/code.bin --ctx 32768 --ram-gb 24 --vram-gb 6.5 --follow $C/qwen-engine/lead-exact-code-250.bin
KEYHOLE_IQ4=$C/qwen-lossy/DIR KEYHOLE_KV16=1 $E run $MFLASH $WARMQ $C/qwen-ref/prose-tokens.bin --ctx 32768 --ram-gb 24 --vram-gb 6.5 --follow $C/qwen-engine/lead-exact-prose-250.bin
    expect for iq4-finer: "same most likely token at 241 (96.8%), KL 1.37e-2" and "241 (96.8%), KL 7.48e-3"
the speed, the two sets in one job:
KEYHOLE_TIMES=1 KEYHOLE_IQ4=$C/qwen-lossy/DIR KEYHOLE_KV16=1 $E run $MFLASH $WARMQ $C/qwen-engine/code.bin --tokens 200 --ctx 32768 --batch 1024 --ram-gb 24 --no-wait 0
the rounding (the inputs: two rig jobs; then a job a tensor, some 90 s):
$L tokens        $PYCPU -I lab/qwen4.py run $MFLASH $C/qwen-lossy/finer/calib-tokens.json $C/qwen-lossy/finer/calib 108   (twice)
$L pilot $MFLASH 24        $L pilot $MFLASH 27
```

### Not done, not checked

- **One code text, one prose text, one run each.** The chosen set is under the bar by 9% on
  the one code reply there is, with both its neighbours 20% over it; no other code reply
  was followed, and nothing past 250 tokens. A second kept exact code reply and the five
  sets followed on it would be three rig jobs, and would say whether the plateau has a
  slope.
- **No distance under never waiting**, no session, no task with the chosen set; not with
  `--head`, the context going back, pictures, or a context other than 32,768. The third
  pass ran a session and five tasks with today's set, which is further from exact.
- **No plan without `KEYHOLE_KV16`.**
- **Which rows of an early `attn_qkv_gate` cost** (its queries, keys, values or gates) was
  not looked at: a plan by rows would need more of the engine than its loading.
- **No copy rounded by GPTQ was made or run in the engine**; the pilot is two tensors, the
  second cut off after three rows; more than 900 positions were not recorded.
- `C/qwen-lossy/finer/` is 6.8 GB: `calib/` 2.5 GB (the pass's states; `pilot` reads
  them), `plans/` 4.3 GB (the six sets tried, `late` being the chosen one again). All of
  it is remade by the commands above; `iq4-finer/` is 0.7 GB.
- No control was run.

## What no rounding gives: the experts packed without loss, and as factors (2026-11-28)

Two ways to hold the 4-bit experts in fewer bytes that would leave the rounding as it is, measured on the
files themselves (no rig; `MFLASH` and `MQ8` are the second shards of the 4-bit and the 8-bit file):

```
python -I lab/qshrink.py entropy MFLASH
python -I lab/qshrink.py rank MFLASH MQ8
```

- **Packed without loss: 5.4% at most.** In 64 MB of an experts' tensor (`blk.27.ffn_up_exps`) an index
  holds 3.903 bits of its 4 and a block's scale 11.27 of its 16, so the best static code needs 4.255
  bits a weight where the file has 4.5; zlib, bz2 and lzma make 16 MB of the raw bytes 1.9, 0.0 and 1.3%
  smaller. The mixers' tensors hold a little less (3.51 and 3.80 bits an index: 12.9 and 7.1%). The
  experts are 68.15 GB of the file's 102.04 (the n-gram table 28.80, the Q8_0 tensors 4.79), and VRAM
  and RAM hold about 48% of them: a code that saved 5.4% would fit some 640 experts more, and it would
  have to be undone at every use, since the kernels read a block's indices where they lie and a code
  of varying length has no such place.
- **As two factors, or as a sum of Kronecker products: ten times further from the weights than the
  rounding is.** Eight matrices (experts 3 and 200 of `blk.9.ffn_up_exps`, `blk.27.ffn_up_exps`,
  `blk.27.ffn_down_exps`, `blk.40.ffn_gate_exps`), each 640 by 2,560 or 2,560 by 640, as the 8-bit file holds them;
  errors are of the matrix's own norm:

| the form | its size beside the 4-bit matrix | how far from the 8-bit file's matrix |
|---|---|---|
| the 4-bit file's own matrix | 1 | 7.7 to 7.8% |
| two factors of rank 271 (of 640), in Q8_0 | 1 | 55 to 59% |
| two factors of rank 135 | 0.5 | 74 to 78% |
| two factors as close as the 4-bit file: rank 622 to 625 | 2.3 | 7.7 to 7.8% |
| 330 Kronecker products (of 1,024), the best of 16 splits, in Q8_0 | 1 | 59 to 60% |
| 165 Kronecker products | 0.5 | 78% |

  A matrix's singular values run from 1.04 to 1.70 at the top to 0.28 to 0.33 at the end, 0.57 to 0.64 in
  the middle: there are no directions to drop. A sum of Kronecker products is a tensor network of two
  sites (a matrix product operator) whose bond is as wide as the sum is long; its best form comes from the
  singular values of the matrix rearranged block by block.

Not tested: other tensors and experts than these; a tensor network of more than two sites; a factored
form trained again after the cut, which a model of this size does not allow on one PC; the 8-bit file's
own distance from the weights as trained. No control was run.
