# unsloth's GGUF files of Qwen4-35B-A3B

The engine runs the files most people download of Qwen4-35B-A3B ([qwen4-35b.md](qwen4-35b.md)):
unsloth's "UD" quantizations, whose tensors are in ggml's K-quants and IQ4_XS, of a packing that
changes by tensor and by layer. It computes each weight as ggml's f32 value, and its output is the
lab's reference of the same file's weights, as for the model's other files. This page says which
files run, what they hold, how the engine reads them, how close each is to the model's 8-bit file,
and how fast each is. The measurements and their commands are in
[results/quants.md](../results/quants.md).

## Which files

From `unsloth/Qwen4-35B-A3B-GGUF` (revision `85a51187`), each in two parts, the second the n-gram
table alone; put them in `models/Qwen4-35B-A3B-UD-GGUF/` and name the first part:

| file | the first part (the second) | the routed experts | its distance from the 8-bit file (KL, code and prose) | the same reply written, tok/s, and against the 4-bit-experts file |
|---|---|---|---|---|
| `Qwen4-35B-A3B-UD-IQ4_XS-0000N-of-00002.gguf` | 20.5 GB (11.5) | 17.4 GB | 1.8e-2, 3.6e-2 | 134.9, +1% |
| `Qwen4-35B-A3B-UD-Q4_K_M-0000N-of-00002.gguf` | 23.7 GB (11.5) | 20.2 GB | 1.2e-2, 3.4e-2 | 118.2, −12% |
| `Qwen4-35B-A3B-UD-Q4_K_XL-0000N-of-00002.gguf` | 24.7 GB (11.5) | 21.4 GB | 9.4e-3, 2.7e-2 | 119.2, −11% |
| `Qwen4-35B-A3B-UD-Q5_K_M-0000N-of-00002.gguf` | 27.0 GB (15.4) | 23.6 GB | 5.9e-3, 2.0e-2 | 115.0, −14% |
| `Qwen4-35B-A3B-UD-Q5_K_XL-0000N-of-00002.gguf` | 27.8 GB (15.4) | 24.1 GB | 4.7e-3, 1.2e-2 | 106.5, −20% |
| `Qwen4-35B-A3B-UD-Q6_K_XL-0000N-of-00002.gguf` | 30.5 GB (21.8) | 26.4 GB | 5.4e-3, 6.2e-3 | 103.8, −22% |

The second parts are shared: UD-IQ4_XS's and UD-Q4_K_XL's are UD-Q4_K_M's byte for byte, UD-Q5_K_XL's
UD-Q5_K_M's, and UD-Q6_K_XL's the 8-bit file's. For scale: the 4-bit-experts file made from the
8-bit one ([qwen4-35b.md](qwen4-35b.md) section 9) is 1.4e-2 and 3.9e-2 from the 8-bit file, and
wrote the same reply at 133.9 tok/s: every file wrote one kept reply of 600 tokens after the code
prompt, with the drafting head and the 4-bit word's settings, every token's logits kept, which costs
each some 10% ([results/quants.md](../results/quants.md), "The CPU's experts of several inputs, and
an AVX2 path"). After a session-like prompt, in an earlier sitting, UD-Q4_K_M and UD-Q4_K_XL were 9
to 10% slower than the 4-bit-experts file. Each file's own reply is written at its own speed again, as its drafts are kept
more or less often (UD-Q4_K_M's own code reply 138 tok/s, the 4-bit-experts file's 138).

What each holds where the model's 8-bit file holds Q8_0:

| | UD-IQ4_XS | UD-Q4_K_M | UD-Q4_K_XL | UD-Q5_K_M | UD-Q5_K_XL | UD-Q6_K_XL |
|---|---|---|---|---|---|---|
| experts: gate and up | IQ4_XS | IQ4_XS (layers 0 to 7), Q4_K (8 to 31), Q5_K (32 to 39) | Q4_K (0 to 23), Q5_K (24 to 39) | Q5_K | Q5_K (0 to 31), Q6_K (32 to 39) | Q6_K |
| experts: down | Q4_K | Q5_K (0 to 31), Q6_K (32 to 39) | Q5_K (0 to 15), Q6_K (16 to 39) | Q6_K | Q6_K | Q6_K |
| attn_qkv_gate | Q5_K | Q8_0 | Q8_0 | Q6_K | Q8_0 | Q8_0 |
| the mixers' up products (hc_attn_up, hc_ffn_up) | Q6_K | Q8_0 | Q8_0 | Q8_0 | Q8_0 | Q8_0 |
| the output matrix | Q6_K | Q8_0 | Q6_K | Q8_0 | Q8_0 | Q8_0 |
| the embedding | Q5_K | Q5_K | IQ4_NL | Q5_K | Q6_K | Q8_0 |
| the n-gram layer's ple_key and ple_value | BF16 | BF16 | BF16 | BF16 | BF16 | BF16 |
| the n-gram table | IQ4_NL | IQ4_NL | IQ4_NL | Q5_1 | Q5_1 | Q8_0 |

## How the engine reads them

- **The packings.** Q4_K and Q6_K were in the engine already; Q5_K (Q4_K with
  a fifth bit a code) and IQ4_XS (IQ4_NL's levels with a 6-bit scale for every 32 weights) are two
  more decode steps of the same kernels, on the CPU (`engine/src/kquants.rs`, on AVX-512 or on AVX2
  with FMA and F16C, the same bits) and on the GPU (`kquant_kernels.rs`). A matrix takes in VRAM the bytes it takes in the file.
- **The experts by layer.** The store keeps each layer's packings and sizes, and a slot of RAM and
  of VRAM holds the largest expert of any layer: in UD-Q4_K_M a layer of 1.84 or 1.90 MB experts
  leaves the rest of its 2.30 MB slots unused (slots of each layer's size would hold 17% more of
  them, some 2% of speed by a measurement on the 4-bit-experts file; not built). The GPU's kernels
  go by the layer's packings (`qwen4/quants.rs`); the CPU computes RAM's experts within 10% of
  RAM's rate for one and two inputs (a few rows side by side, Q4_K's and IQ4_XS's weights by lookup),
  an expert's gate and up for five inputs or more over tiles of the columns (`results/quants.md`, "The CPU's
  K-quant experts over their columns in tiles"), and most of a written token's CPU experts are of one input. What the K-quant files lose in the
  table above is mostly how many of their picks fall to the CPU, as VRAM holds fewer and larger
  experts; the moves pack and unpack them.
- **The rest.** attn_qkv_gate in a K-quant is a product of its own beside ssm_beta_alpha's (Q8_0);
  the mixers' up products in Q6_K go through the three kernels the fused one stands for; the output
  matrix, the embedding's rows (Q8_0, IQ4_NL or a K-quant), BF16's products and the n-gram rows of
  IQ4_NL and Q5_1 each by its type.

## Exact

As for every file of the model ([qwen4-35b.md](qwen4-35b.md), "The gate"): the lab's 32-bit
reference (`lab/qwen4.py`, which reads these packings through `lab/kquants.py`) computes the
46-token prose prompt from the file's own weights, and `engine verify` holds the engine to it. On
each of the six files every one of the 1,840 picks is the lab's, the most likely token too at 46
of 46 positions, the KL about 1e-9; a step and a batch give the same bits. The decoders were held
to the lab's to the bit on real rows of every packing, and to the 8-bit file's weights through its
own decoder: each tensor within its packing's rounding of the same weights.

## Running them

Each file has a launcher word, and the Keyhole app lists the files it finds on this PC and starts
them by the same words ([modes.md](modes.md)):

| file | launcher word | RAM it locks |
|---|---|---|
| UD-IQ4_XS | `qwen4-35b-iq4xs` | 16 GB |
| UD-Q4_K_M | `qwen4-35b-q4km` | 16 GB |
| UD-Q4_K_XL | `qwen4-35b-q4kxl` | 16 GB |
| UD-Q5_K_M | `qwen4-35b-q5km` | 16 GB |
| UD-Q5_K_XL | `qwen4-35b-q5kxl` | 17 GB |
| UD-Q6_K_XL | `qwen4-35b-q6kxl` | 17 GB |

(`app/models/catalog.mjs` lists the words and `chat.sh` turns each into the engine's flags.) Every
word is exact to its file and runs it as the 4-bit word `qwen4-35b-q4` runs its file
([qwen4-35b.md](qwen4-35b.md) section 9), with the head's 4-bit copy where it has been made. For
UD-Q4_K_M, `bash chat.sh qwen4-35b-q4km` runs what these settings spell out:

```
KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1   engine/target/release/keyhole-engine.exe serve models/Qwen4-35B-A3B-UD-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf   engine/fixtures/qwen4-35b-warm-wiki-1200.bin --ctx 32768 --ram-gb 16 --head models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf
```

At 16 GB of RAM every expert of each file is in VRAM or RAM (UD-Q4_K_M: 4,372 in VRAM and room for
6,913 in RAM), so no token reads the drive and never waiting has nothing to stand in for; but of
UD-Q5_K_XL and UD-Q6_K_XL, whose largest experts take 2.58 MB, some 180 of the 10,240 are left to the
drive, which `--ram-gb 17` holds too (3,885 in VRAM and 6,556 in RAM; the code reply was as fast
either way, the drive serving 0.2 to 0.3% of its picks). All of UD-Q6_K_XL's experts in RAM alone
would take 26.4 GB. Past a context of 131,072 a full context's keys take the VRAM of experts: of
UD-Q4_K_M and UD-Q4_K_XL 1,666 and 1,642 then stay in VRAM, 16 GB of RAM leave some 1,660 and 1,690
to the drive, and the launcher locks 21 GB for these two, which hold them all with the room the
moves need ([results/quants.md](../results/quants.md), "A context of 262,144 with 16-bit keys":
UD-Q4_K_XL wrote 74.1 tok/s for 70.6, the IQ4_NL-experts file 88.4 at 16 GB). The
drafting head is the model's own file (`mtp-Qwen4-35B-A3B-Q8_0.gguf` or its 4-bit copy), which
these downloads do not hold; the drafting layer in each first part is left on the drive.

## Not checked

The head against the lab's on these files; the indexer at a budget of 8 and going back to a
checkpoint on them (their code is the other files');
answers to tasks, sessions and long contexts; llama.cpp on them; the AVX2 path on a CPU that has no
AVX-512 (it was run only forced on one that has it, [results/avx2.md](../results/avx2.md)). [results/quants.md](../results/quants.md),
"Not checked".
