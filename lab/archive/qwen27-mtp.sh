#!/usr/bin/env bash
# Rule 2's control, Qwen3.8-27B all in VRAM on llama.cpp, with and without its own MTP head
# (unsloth's MTP/mtp-Qwen3.8-27B-Q4_0.gguf), on the requests of lab/qwen4_mtp_llama.py: one rig job.
#
#   PY=python bash lab/archive/qwen27-mtp.sh NAME WHICH N_PREDICT [none | mtp N]
set -u
name=$1 which=$2 n=$3 mode=${4:-none} k=${5:-3}
MAIN=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
LLAMA=$MAIN/tools/llama.cpp/b12675-vulkan
M=$MAIN/models/Qwen3.8-27B-GGUF
out=$MAIN/results/cache/qwen-mtp/$name
flags=(-m "$M/Qwen3.8-27B-UD-Q3_K_XL.gguf" -ngl 99 -c 4096 -fit off)
[ "$mode" = mtp ] && flags+=(-md "$M/MTP/mtp-Qwen3.8-27B-Q4_0.gguf" --spec-type draft-mtp --spec-draft-n-max "$k" -ngld 99)
while :; do
    bash "$MAIN/rig.sh" qwen27-mtp 120 "$PY" -I lab/qwen4_mtp_llama.py "$LLAMA/llama-server.exe" "$out" "$which" "$n" "${flags[@]}"
    status=$?
    [ "$status" -ne 75 ] && break
done
[ "$mode" != none ] && [ "$status" -eq 0 ] && "$PY" -I lab/qwen4_mtp_llama.py drafts "$out"
exit "$status"
