#!/usr/bin/env bash
# lab/qwen4.py against llama.cpp on one prompt, every step a rig job of at most 120 seconds.
#
#   PY=python bash lab/qwen4-check.sh PROMPT.txt OUT [--top-k N]
#
# llama.cpp's llama-results writes its tokens and f32 logits at every position, once on the
# CPU alone (activations rounded to 8 bits, K and V in f32) and once with the GPU (experts
# on the CPU). Then lab/qwen4.py runs on the same tokens twice: exact, and rounding
# activations as llama.cpp's CPU code does. Then the four are compared. --top-k N gives
# both the same indexer budget (positions), so that a short prompt exercises the sparse
# attention. Started again after a stop, it goes on from what OUT already holds.
#
# Writes OUT-llama-cpu.gguf, OUT-llama-gpu.gguf, OUT-tokens.json, OUT-exact/, OUT-like-cpu/.
set -u
prompt=$1 out=$2
shift 2
MAIN=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
LLAMA=$MAIN/tools/llama.cpp/b12675-vulkan
MODEL=$MAIN/models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf
over=() ours=()
if [ "${1:-}" = "--top-k" ]; then
    over=(--override-kv "qwen4exp.attention.indexer.top_k=int:$2")
    ours=(--top-k "$2")
fi

rig() { # one rig job; asks again while the turn does not come (exit 75)
    while :; do
        bash "$MAIN/rig.sh" qwen4-check 120 "$@"
        status=$?
        [ "$status" -ne 75 ] && return "$status"
    done
}

common=(-m "$MODEL" -f "$prompt" -c 512 -t 8 -nr -fit off "${over[@]}")
[ -f "$out-llama-cpu.gguf" ] || rig "$LLAMA/llama-results.exe" "${common[@]}" -o "$out-llama-cpu.gguf" -ngl 0 -dev none -fa off -ctk f32 -ctv f32 || exit 1
[ -f "$out-llama-gpu.gguf" ] || rig "$LLAMA/llama-results.exe" "${common[@]}" -o "$out-llama-gpu.gguf" -ngl 99 --cpu-moe || exit 1
[ -f "$out-tokens.json" ] || rig "$PY" -I lab/qwen4.py tokens "$out-llama-cpu.gguf" "$out-tokens.json" || exit 1
for pass in exact like-cpu; do
    flags=("${ours[@]}")
    [ "$pass" = like-cpu ] && flags+=(--like-llama-cpu)
    while [ ! -f "$out-$pass/logits.npy" ]; do
        rig "$PY" -I lab/qwen4.py run "$MODEL" "$out-tokens.json" "$out-$pass" 105 "${flags[@]}" || exit 1
    done
done
rig "$PY" -I lab/qwen4.py compare "$out-exact" "$out-llama-cpu.gguf" "$out-llama-gpu.gguf"
rig "$PY" -I lab/qwen4.py compare "$out-like-cpu" "$out-llama-cpu.gguf"
rig "$PY" -I lab/qwen4.py same "$out-exact" "$out-like-cpu"
