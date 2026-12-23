#!/usr/bin/env bash
# The checks of GLM-4.7-Flash's (and, on its own branch, NemoChonk-Nano's) support that need the real files and the
# reference PC's GPU, which the cloud VM that wrote the code had neither of. Run from the repository's root, on the
# branch that has the model's code (feat/glm47-flash; feat/nemochonk-nano for --nemochonk), one step at a time or all:
#
#   bash scripts/verify_glm47_nemochonk.sh download      # the files (about 17.5 GB for GLM; --nemochonk adds 57 GB)
#   bash scripts/verify_glm47_nemochonk.sh llama         # llama.cpp at the commit the records name, CPU, and the lab's tools
#   bash scripts/verify_glm47_nemochonk.sh engine        # the engine and every unit test, the GPU's included
#   bash scripts/verify_glm47_nemochonk.sh glm           # GLM-4.7-Flash's gates against llama.cpp and the lab
#   bash scripts/verify_glm47_nemochonk.sh nemochonk     # NemoChonk-Nano's (feat/nemochonk-nano; NEMOCHONK=1 downloads it)
#   bash scripts/verify_glm47_nemochonk.sh all           # all of the above; NemoChonk's only with NEMOCHONK=1
#
# Everything it writes goes to $OUT (results/cache/verify by default; not in git), and every number it prints is
# measured there: the summary's TBD lines are filled from those outputs by hand, never by guess.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
MODELS=${MODELS:-$ROOT/models}
OUT=${OUT:-$ROOT/results/cache/verify}
LLAMA_DIR=${LLAMA_DIR:-$ROOT/tools/llama.cpp-src}
# ggml-org/llama.cpp master of 2026-12-22: GLM-4.7-Flash's deepseek2 graph, and NemoChonk (PR #35028, 80ca635;
# its MTP, #35052; its recurrent rollback, #35206) already merged.
LLAMA_COMMIT=${LLAMA_COMMIT:-5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098}
E=$ROOT/engine/target/release/keyhole-engine
PY="python3 -I"
mkdir -p "$OUT" "$MODELS"

GLM=${GLM:-$MODELS/GLM-4.7-Flash-GGUF/GLM-4.7-Flash-UD-Q4_K_XL.gguf}
GLM_Q4KM=${GLM_Q4KM:-$MODELS/GLM-4.7-Flash-GGUF/GLM-4.7-Flash-Q4_K_M.gguf}
NEMO=${NEMO:-$MODELS/NemoChonk-Nano-95B-A7B-Preview-GGUF/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf}
NEMO_MTP=${NEMO_MTP:-$MODELS/NemoChonk-Nano-95B-A7B-Preview-GGUF/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf}

say() { printf '\n== %s\n' "$*"; }
log() { tee -a "$OUT/verify.log"; }

download() {
    say "downloading (huggingface-cli; 'pip install -U huggingface_hub' if it is missing)"
    huggingface-cli download unsloth/GLM-4.7-Flash-GGUF GLM-4.7-Flash-UD-Q4_K_XL.gguf --local-dir "$MODELS/GLM-4.7-Flash-GGUF"
    # Optional, to tell a packing's fault from the model's: Q4_K_M, 18.3 GB.
    [ "${WITH_Q4KM:-0}" = 1 ] && huggingface-cli download unsloth/GLM-4.7-Flash-GGUF GLM-4.7-Flash-Q4_K_M.gguf --local-dir "$MODELS/GLM-4.7-Flash-GGUF"
    if [ "${NEMOCHONK:-0}" = 1 ]; then
        huggingface-cli download unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF --include "UD-Q4_K_XL/*" --local-dir "$MODELS/NemoChonk-Nano-95B-A7B-Preview-GGUF"
        huggingface-cli download unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf --local-dir "$MODELS/NemoChonk-Nano-95B-A7B-Preview-GGUF"
        # The K-quant fallback, to tell MXFP4's faults from the rest: WITH_NEMO_Q4KM=1.
        [ "${WITH_NEMO_Q4KM:-0}" = 1 ] && huggingface-cli download mrfakename/NemoChonk-Nano-95B-A7B-Preview-GGUF --include "*Q4_K_M*" --local-dir "$MODELS/NemoChonk-Nano-95B-A7B-Preview-GGUF-mrfakename"
    fi
    true
}

llama() {
    say "llama.cpp $LLAMA_COMMIT, CPU only (the reference), and the lab's two programs against it"
    if [ ! -d "$LLAMA_DIR/.git" ]; then git clone https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"; fi
    git -C "$LLAMA_DIR" fetch origin "$LLAMA_COMMIT" && git -C "$LLAMA_DIR" checkout -q "$LLAMA_COMMIT"
    cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build-cpu" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_VULKAN=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
    cmake --build "$LLAMA_DIR/build-cpu" -j"$(nproc)" --target llama llama-tokenize llama-server
    local L=$LLAMA_DIR B=$LLAMA_DIR/build-cpu/bin
    g++ -O2 -std=c++17 lab/llama_logits.cpp -I$L/include -I$L/ggml/include -L$B -lllama -lggml -lggml-base -Wl,-rpath,$B -o "$OUT/llama_logits"
    g++ -O1 -std=c++17 -I$L/src -I$L/include lab/llama_split.cpp $L/src/unicode.cpp $L/src/unicode-data.cpp -o "$OUT/llama_split"
}

engine() {
    say "the engine, and every unit test on this PC's GPU (the four of glm4lite::kernels ask for the CPU's bits where the GPU fuses fma)"
    cargo build --release --offline --manifest-path engine/Cargo.toml 2>&1 | tail -1 | log
    cargo test --release --offline --manifest-path engine/Cargo.toml -- --nocapture 2>&1 | grep -E '^test result|FAILED|ATTEND on|ROUTE on|scores on' | log
}

# The prompts: prose, code and a long one, each tokenized by llama.cpp and by the engine (they must agree).
prompts() {
    local model=$1 tag=$2
    printf 'The history of the printing press begins in the fifteenth century, when' > "$OUT/$tag-prose.txt"
    sed -n 1,60p engine/src/glm4lite.rs > "$OUT/$tag-code.txt"
    head -c "${LONG_BYTES:-6000}" docs/architecture.md > "$OUT/$tag-long.txt"   # about 1,500 tokens; its logits are 0.9 GB
    for p in prose code long; do
        "$LLAMA_DIR/build-cpu/bin/llama-tokenize" -m "$model" -f "$OUT/$tag-$p.txt" --ids --no-bos --log-disable 2>/dev/null | tail -1 > "$OUT/$tag-$p.llama-ids.txt"
        $E tokens "$model" "@$OUT/$tag-$p.txt" "$OUT/$tag-$p.bin" > "$OUT/$tag-$p.engine-ids.txt"
        python3 -c "import json,sys; a=json.load(open(sys.argv[1])); b=[int(x) for x in open(sys.argv[2]).read().split()]; print(sys.argv[3], 'tokens the same as llama.cpp:' , a==b, len(a), len(b))" \
            "$OUT/$tag-$p.llama-ids.txt" "$OUT/$tag-$p.engine-ids.txt" "$tag-$p" | log
    done
}

glm() {
    [ -f "$GLM" ] || { echo "no $GLM: run the download step"; exit 1; }
    say "GLM-4.7-Flash: the file, its packings, the plan for 16 GB of VRAM and 32 GB of RAM"
    $E glm info "$GLM" | log
    say "GLM-4.7-Flash: the tokenizer against llama.cpp's (texts of the lab) and the three prompts"
    $PY lab/glm4lite.py texts "$LLAMA_DIR/build-cpu/bin/llama-tokenize" "$GLM" "$OUT/glm-texts.bin" | log
    $E tokcheck "$GLM" "$OUT/glm-texts.bin" | log
    prompts "$GLM" glm
    say "GLM-4.7-Flash: llama.cpp's logits (CPU, KV cache in f32), the engine's exact path, and the lab's 32-bit reference"
    for p in prose code long; do
        "$OUT/llama_logits" "$GLM" "$OUT/glm-$p.bin" "$OUT/glm-$p.llama.bin" 2>/dev/null
        $E glm run "$GLM" "$OUT/glm-$p.bin" "$OUT/glm-$p.engine.bin" --picks "$OUT/glm-$p.engine-picks.bin" 2>&1 | tail -3 | log
        $E glm compare "$OUT/glm-$p.llama.bin" "$OUT/glm-$p.engine.bin" 154880 | log
    done
    say "GLM-4.7-Flash: the gate on the prose prompt (slow: the lab reads every weight in numpy)"
    $PY lab/glm4lite.py run "$GLM" "$OUT/glm-prose.bin" "$OUT/glm-prose.lab.bin" --picks "$OUT/glm-prose.lab-picks.bin" | log
    $E glm compare "$OUT/glm-prose.lab.bin" "$OUT/glm-prose.engine.bin" 154880 | log      # KL about 1e-9 or less
    $E glm picks "$OUT/glm-prose.lab-picks.bin" "$OUT/glm-prose.engine-picks.bin" 46 4 | log   # every pick the same
    say "GLM-4.7-Flash: a batch gives a step's bits (the hashes must be one), and AVX2 gives AVX-512's (where the CPU has both)"
    for b in 1 7 64; do $E glm run "$GLM" "$OUT/glm-code.bin" "$OUT/x.bin" --batch $b 2>/dev/null | log; done
    KEYHOLE_SIMD=scalar $E glm run "$GLM" "$OUT/glm-prose.bin" "$OUT/x.bin" 2>/dev/null | log
    $E glm run "$GLM" "$OUT/glm-prose.bin" "$OUT/x.bin" 2>/dev/null | log
    say "GLM-4.7-Flash: 64 tokens written after the code prompt, without and with drafts copied from the context (one hash)"
    for d in 0 8; do $E glm write "$GLM" "$OUT/glm-code.bin" 64 --drafts $d | tail -1 | log; done
    say "GLM-4.7-Flash: summary (fill from the lines above; nothing here is measured until it is)"
    cat <<'TXT' | log
  tokenizer: texts the same as llama.cpp's:            TBD (tokcheck)
  prompts' tokens the same (prose, code, long):        TBD
  picks the same as the lab's (prose):                 TBD of TBD
  KL from the lab's reference (prose):                 TBD (gate: about 1e-9)
  the same most likely token as llama.cpp (3 prompts): TBD of TBD, margins where not: TBD
  hashes of --batch 1, 7, 64:                          TBD (must be one)
  write --drafts 0 and 8: hash, passes, drafts kept:    TBD (one hash)
  exact CPU path, seconds a position (not the fast path): TBD
  GPU kernels' scores the CPU's bits on the RX 9070 XT:  TBD (cargo test, 'scores on')
  tok/s of the GPU path:                               not written yet (docs/glm47-flash.md, "What is not done")
TXT
}

nemochonk() {
    [ -f "$NEMO" ] || { echo "no $NEMO: run NEMOCHONK=1 bash $0 download"; exit 1; }
    local V=${NEMO_VOCAB:-262144} MOE=${NEMO_MOE_BLOCKS:-28} USED=${NEMO_USED:-10}
    say "NemoChonk-Nano: the file (both parts), its blocks and packings"
    $E nemo info "$NEMO" | log
    say "NemoChonk-Nano: the prompts, cut by llama.cpp (the engine has no tekken pre-tokenizer yet: docs/nemochonk-nano.md)"
    printf 'The history of the printing press begins in the fifteenth century, when' > "$OUT/nemo-prose.txt"
    sed -n 1,40p engine/src/nemochonk.rs > "$OUT/nemo-code.txt"
    for p in prose code; do
        "$LLAMA_DIR/build-cpu/bin/llama-tokenize" -m "$NEMO" -f "$OUT/nemo-$p.txt" --ids --log-disable 2>/dev/null | tail -1 \
            | python3 -c "import json,struct,sys; ids=json.load(sys.stdin); open(sys.argv[1],'wb').write(struct.pack(f'<{len(ids)}I',*ids)); print(sys.argv[1], len(ids), 'tokens')" "$OUT/nemo-$p.bin" | log
    done
    say "NemoChonk-Nano: llama.cpp's logits (CPU, caches in f32) against the engine's exact path"
    for p in prose code; do
        "$OUT/llama_logits" "$NEMO" "$OUT/nemo-$p.bin" "$OUT/nemo-$p.llama.bin" 2>/dev/null
        $E nemo run "$NEMO" "$OUT/nemo-$p.bin" "$OUT/nemo-$p.engine.bin" --picks "$OUT/nemo-$p.engine-picks.bin" 2>&1 | tail -4 | log
        $E glm compare "$OUT/nemo-$p.llama.bin" "$OUT/nemo-$p.engine.bin" $V | log
    done
    say "NemoChonk-Nano: the gate on the prose prompt against the lab's 32-bit reference (slow: numpy), and with llama.cpp's Q8_0 rounding of the experts' inputs"
    $PY lab/nemochonk.py run "$NEMO" "$OUT/nemo-prose.bin" "$OUT/nemo-prose.lab.bin" --picks "$OUT/nemo-prose.lab-picks.bin" | log
    $E glm compare "$OUT/nemo-prose.lab.bin" "$OUT/nemo-prose.engine.bin" $V | log      # KL about 1e-9 or less
    $E glm picks "$OUT/nemo-prose.lab-picks.bin" "$OUT/nemo-prose.engine-picks.bin" $MOE $USED | log   # 28 MoE blocks, 10 picks
    $PY lab/nemochonk.py run "$NEMO" "$OUT/nemo-prose.bin" "$OUT/nemo-prose.lab-like.bin" --like-llama-cpu | log
    $E glm compare "$OUT/nemo-prose.llama.bin" "$OUT/nemo-prose.lab-like.bin" $V | log   # small where the experts are MXFP4
    say "NemoChonk-Nano: a batch gives a step's bits (the hashes must be one), and AVX2's and the plain path's are AVX-512's"
    for b in 1 7; do $E nemo run "$NEMO" "$OUT/nemo-code.bin" "$OUT/x.bin" --batch $b 2>/dev/null | tail -1 | log; done
    $E nemo run "$NEMO" "$OUT/nemo-code.bin" "$OUT/x.bin" 2>/dev/null | tail -1 | log
    KEYHOLE_SIMD=avx2 $E nemo run "$NEMO" "$OUT/nemo-prose.bin" "$OUT/x.bin" 2>/dev/null | tail -1 | log
    KEYHOLE_SIMD=scalar $E nemo run "$NEMO" "$OUT/nemo-prose.bin" "$OUT/x.bin" 2>/dev/null | tail -1 | log
    $E nemo run "$NEMO" "$OUT/nemo-prose.bin" "$OUT/x.bin" 2>/dev/null | tail -1 | log
    say "NemoChonk-Nano: 32 tokens written after the code prompt, without and with drafts copied from the context (one hash)"
    for d in 0 8; do $E nemo write "$NEMO" "$OUT/nemo-code.bin" 32 --drafts $d | tail -1 | log; done
    if [ "${NEMO_LONG:-0}" = 1 ]; then
        say "NemoChonk-Nano: past 2,048 positions, where the indexer starts to choose (slow: some 2,500 positions on the exact path)"
        head -c 10000 docs/architecture.md > "$OUT/nemo-long.txt"
        "$LLAMA_DIR/build-cpu/bin/llama-tokenize" -m "$NEMO" -f "$OUT/nemo-long.txt" --ids --log-disable 2>/dev/null | tail -1 \
            | python3 -c "import json,struct,sys; ids=json.load(sys.stdin); open(sys.argv[1],'wb').write(struct.pack(f'<{len(ids)}I',*ids)); print(sys.argv[1], len(ids), 'tokens')" "$OUT/nemo-long.bin" | log
        "$OUT/llama_logits" "$NEMO" "$OUT/nemo-long.bin" "$OUT/nemo-long.llama.bin" 2>/dev/null
        $E nemo run "$NEMO" "$OUT/nemo-long.bin" "$OUT/nemo-long.engine.bin" 2>&1 | tail -3 | log
        $E glm compare "$OUT/nemo-long.llama.bin" "$OUT/nemo-long.engine.bin" $V | log
    fi
    say "NemoChonk-Nano: summary (fill from the lines above; nothing here is measured until it is)"
    cat <<'TXT' | log
  the file: NemoChonk-Nano's numbers, its experts' packing:   TBD (engine nemo info)
  picks the same as the lab's (prose):                         TBD of TBD
  KL from the lab's reference (prose):                         TBD (gate: about 1e-9)
  llama.cpp against the lab with its Q8_0 rounding (prose):    TBD
  the same most likely token as llama.cpp (2 prompts):         TBD of TBD, margins where not: TBD
  hashes of --batch 1, 7 and whole; AVX2, plain, AVX-512:      TBD (must be one each)
  write --drafts 0 and 8: hash, passes, drafts kept:          TBD (one hash)
  the indexer's ties decided by ggml's heap order (long):      TBD (NEMO_LONG=1)
  exact CPU path, seconds a position (not the fast path):      TBD
  tok/s of a GPU path:                                         not written yet (docs/nemochonk-nano.md, "What is not done")
TXT
}

case "${1:-all}" in
    download) download ;;
    llama) llama ;;
    engine) engine ;;
    glm) glm ;;
    nemochonk) nemochonk ;;
    all) download; llama; engine; glm; if [ "${NEMOCHONK:-0}" = 1 ]; then nemochonk; fi ;;
    *) sed -n 2,13p "$0"; exit 2 ;;
esac
