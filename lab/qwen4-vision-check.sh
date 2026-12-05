#!/usr/bin/env bash
# lab/qwen4_vision.py against llama.cpp b12675, every step a rig job of at most 120 seconds.
#
#   PY=python bash lab/qwen4-vision-check.sh OUT [embd|prompts]
#
# embd: the test pictures (lab/qwen4_vision.py images), then each picture's embeddings four ways:
# llama.cpp's projector on the GPU and on the CPU (lab/qwen4_vision_llama.py, through mtmd.dll),
# ours exact, and ours with llama.cpp's tanh GELU in the merger; then all compared with ours.
# prompts: two image prompts on the big model, an OCR one and a shapes one. llama-server (GPU
# with experts on the CPU, and for OCR also the CPU alone) writes a short greedy reply with the
# ten most likely tokens at each step; lab/qwen4.py runs the prompt and that reply with our
# embeddings; the probabilities are compared. Started again after a stop, it goes on from what
# OUT already holds. Writes OUT/images, OUT/embd, OUT/<prompt>-*.
set -u
out=$1 what=${2:-all}
MAIN=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
MODEL=$MAIN/models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf
MMPROJ=$MAIN/models/Qwen3.8-Flash-Next-GGUF/mmproj-Qwen3.8-Flash-Next-Q8_0.gguf
V=lab/qwen4_vision.py L=lab/qwen4_vision_llama.py
PICS="shapes odd-300x200 ocr page"
mkdir -p "$out/embd"

rig() { # one rig job; asks again while the turn does not come (exit 75)
    while :; do
        bash "$MAIN/rig.sh" qwen4-vision-check 120 "$@"
        status=$?
        [ "$status" -ne 75 ] && return "$status"
    done
}
missing() { for f in "$@"; do [ -f "$f" ] || return 0; done; return 1; }
E=$out/embd

if [ "$what" != prompts ]; then
    [ -f "$out/images/screen.png" ] || rig "$PY" -I $V images "$out/images" || exit 1
    # One job does all of a kind and skips what is done, so a job cut by its time limit is run again.
    while missing $(for p in $PICS; do echo $E/$p-llama-gpu.npy $E/$p-llama-cpu.npy; done); do
        rig bash -c "for p in $PICS; do for d in gpu cpu; do [ -f $E/\$p-llama-\$d.npy ] || '$PY' -I $L embd $out/images/\$p.png $E/\$p-llama-\$d.npy \$([ \$d = cpu ] && echo --cpu) 2>>$E/llama.log || exit 1; done; done" || exit 1
    done
    while missing $(for p in $PICS; do echo $E/$p-ours.npy $E/$p-ours-tanh.npy; done); do
        rig bash -c "for p in $PICS; do for t in '' -tanh; do [ -f $E/\$p-ours\$t.npy ] || '$PY' -I $V embed $MMPROJ $out/images/\$p.png $E/\$p-ours\$t.npy \${t:+--tanh-merger} || exit 1; done; done" || exit 1
    done
    # Ours with llama.cpp's CPU rounding, against its CPU run; and three deliberate mistakes on the OCR picture.
    while missing $(for p in $PICS; do echo $E/$p-ours-likecpu.npy; done) $E/ocr-bug-swap-axes.npy $E/ocr-bug-raster-merge.npy $E/ocr-bug-no-pos-table.npy; do
        rig bash -c "for p in $PICS; do [ -f $E/\$p-ours-likecpu.npy ] || '$PY' -I $V embed $MMPROJ $out/images/\$p.png $E/\$p-ours-likecpu.npy --like-llama-cpu || exit 1; done
                     for b in swap-axes raster-merge no-pos-table; do [ -f $E/ocr-bug-\$b.npy ] || '$PY' -I $V embed $MMPROJ $out/images/ocr.png $E/ocr-bug-\$b.npy --bug \$b || exit 1; done" || exit 1
    done
    rig bash -c "for p in $PICS; do '$PY' -I $V compare $E/\$p-ours.npy $E/\$p-llama-gpu.npy $E/\$p-llama-cpu.npy $E/\$p-ours-tanh.npy $E/\$p-ours-likecpu.npy; '$PY' -I $V compare $E/\$p-llama-gpu.npy $E/\$p-llama-cpu.npy $E/\$p-ours-tanh.npy; '$PY' -I $V compare $E/\$p-llama-cpu.npy $E/\$p-ours-likecpu.npy; done
                 '$PY' -I $V compare $E/ocr-ours.npy $E/ocr-bug-swap-axes.npy $E/ocr-bug-raster-merge.npy $E/ocr-bug-no-pos-table.npy"
    # A 1920 x 1080 screenshot (2,040 tokens): one encode a job, for the time each takes.
    for d in gpu cpu; do
        [ -f $E/screen-llama-$d.npy ] || rig "$PY" -I $L embd "$out/images/screen.png" $E/screen-llama-$d.npy $([ $d = cpu ] && echo --cpu) 2>>$E/llama.log || exit 1
    done
    [ -f $E/screen-ours.npy ] || rig bash -c "time '$PY' -I $V embed $MMPROJ $out/images/screen.png $E/screen-ours.npy" || exit 1
    rig bash -c "'$PY' -I $V compare $E/screen-ours.npy $E/screen-llama-gpu.npy $E/screen-llama-cpu.npy; '$PY' -I $V compare $E/screen-llama-gpu.npy $E/screen-llama-cpu.npy"
fi
[ "$what" = embd ] && exit 0

printf '%s' $'<|im_start|>user\n<__media__>What does the text in the image say? Reply with the text only.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n' > "$out/ocr-prompt.txt"
printf '%s' $'<|im_start|>user\n<__media__>Name each shape in the image and its colour, in one short sentence.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n' > "$out/shapes-prompt.txt"
for p in ocr shapes; do
    for d in gpu $([ $p = ocr ] && echo cpu); do
        [ -f "$out/$p-llama-$d.json" ] || rig "$PY" -I $L serve "$out/images/$p.png" "$out/$p-prompt.txt" 20 "$out/$p-llama-$d.json" $([ $d = cpu ] && echo --cpu) || exit 1
    done
    [ -f "$out/$p-pass.json" ] || rig "$PY" -I $L pass "$out/images/$p.png" "$out/$p-prompt.txt" "$out/$p-llama-gpu.json" "$out/embd/$p-ours.npy" "$out/$p-pass.json" 2>/dev/null || exit 1
    while [ ! -f "$out/$p-exact/logits.npy" ]; do
        rig "$PY" -I lab/qwen4.py run "$MODEL" "$out/$p-pass.json" "$out/$p-exact" 105 || exit 1
    done
    for d in gpu $([ $p = ocr ] && echo cpu); do
        rig "$PY" -I $V probs "$out/$p-exact" "$out/$p-pass.json" "$out/$p-llama-$d.json"
    done
done
rig "$PY" -I $V backends "$out/ocr-llama-gpu.json" "$out/ocr-llama-cpu.json"
