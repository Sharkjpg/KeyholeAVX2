# Naming a token's misses ahead: the trace and the lab (2026-12-11; built, no trace recorded yet)

`docs/negative-results.md` ends two searches the same way: what RAM and VRAM hold lacks foresight, not a
better rule, and the processor's cache as a tier "would come back with a guess that names 70%" of the CPU's
picks, where the next layer's router run one layer early names 48 to 51% with four a layer. Published
predictors (`docs/prior-art.md`, "Reading experts ahead of need") are the next layer's router, tables, an
LSTM and trained gates; none was measured on a model whose expert use is as flat as Qwen4-35B-A3B's. This
is the harness to ask it here, offline, before anything goes into the engine's passes.

## What was built

- **`engine run ... --foresight OUT.bin`** (engine/src/qwen4/foresight.rs; off unless given). Once the
  prompt is read the command sets the existing `record` (as `verify` does), and between two passes it
  writes, for every written position, h′ of every layer (the experts' input, which the router reads), the
  picks, and which experts VRAM held as the pass began (`Qwen4::vram_held`). Nothing in a pass changes and
  without the flag nothing of it runs; with it a token pays the copies and the writes (some 0.33 MB a
  position for Qwen4-35B-A3B), so a traced run's tok/s is not the engine's.
- **`lab/foresight.py`** (numpy only). A miss is a pick VRAM did not hold. For two horizons, the next
  token at the same layer and the same token at the next layer, it trains a linear probe and a two-layer
  MLP a layer at a time on the first 75% of the positions, and on the rest scores the recall of the
  misses among the k experts VRAM did not hold that it ranks highest, against the 70% bar, beside two rules
  with no training (the experts picked now; those picked most in the last 64 tokens). It prints what the
  probes would cost a written token: their weights in f16 and the time to read them from VRAM or RAM.

## Checked, on the CPU

- `cargo build --release` (main's one deprecation warning); `qwen4::foresight::tests` writes a file of two
  passes and reads it back by the layout; `python -I lab/foresight.py self-check FILE` reads that same file
  (`KEYHOLE_FORESIGHT_TEST=FILE`), and on a synthetic trace whose next picks are planted in h′ the linear
  probe names 72.5% of 331 misses at k = 4 where chance is 25%; `eval --dry-run` runs every step.
- What a probe would cost Qwen4-35B-A3B (40 layers, d 2,048, 256 experts, with the picks as features):
  linear 47 MB in f16, read in some 74 us from VRAM a token; MLP of 128 hidden 26 MB, 41 us. By arithmetic.

## To run (the GPU)

    E=engine/target/release/keyhole-engine.exe
    $E run $MUX engine/fixtures/qwen4-35b-warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --tokens 1500 --ctx 32768 --foresight code.fs
    python -I lab/foresight.py eval code.fs --ahead both --k 2,4,8,16

Without the head (no `--head`): with drafts the next token is often run in the same pass. A few thousand
written positions of two or three kinds of text, and the hold-out from a text the probes were not trained
on (`eval A.fs,B.fs` trains on the first 75% of each), before any number goes into a decision.

## Not done

No trace of the real model was recorded (the GPU was not to be used). The misses are VRAM's as the host's map
saw them at the pass's start: a move that lands during the pass counts as held. The probes see one token's
h′; earlier tokens, the drafts' and the head's states are not features yet.
