#!/usr/bin/env bash
# llama.cpp on Qwen3.8-Flash-Next with and without its MTP head, one request per rig job.
#
#   PY=python bash lab/qwen4-mtp.sh NAME WHICH N_PREDICT [none | mtp N | dflash N]
#
# WHICH is a request of lab/qwen4_mtp_llama.py (prose, code, tool, or a comma list).
# Writes results/cache/qwen-mtp/NAME.json and NAME.log; the head's drafts to NAME-drafts.json.
# The model's dense part on the GPU, its experts on the CPU from the page cache (-ngl 99
# --cpu-moe), as for the reference runs of docs/qwen4exp.md; the head all on the GPU.
set -u
name=$1 which=$2 n=$3 mode=${4:-none} k=${5:-3}
MAIN=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
LLAMA=$MAIN/tools/llama.cpp/b12675-vulkan
M=$MAIN/models/Qwen3.8-Flash-Next-GGUF
out=$MAIN/results/cache/qwen-mtp/$name
flags=(-m "$M/Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf" -ngl 99 --cpu-moe -c 4096 -t 8 -fit off)
case $mode in
    mtp) flags+=(-md "$M/mtp-Qwen3.8-Flash-Next-Q4_0.gguf" --spec-type draft-mtp --spec-draft-n-max "$k" -ngld 99) ;;
    dflash) flags+=(-md "$M/dflash-Qwen3.8-Flash-Next-Q4_0.gguf" --spec-type draft-dflash --spec-draft-n-max "$k" -ngld 99) ;;
esac
while :; do
    bash "$MAIN/rig.sh" qwen4-mtp 120 "$PY" -I lab/qwen4_mtp_llama.py "$LLAMA/llama-server.exe" "$out" "$which" "$n" "${flags[@]}"
    status=$?
    [ "$status" -ne 75 ] && break
done
# DFlash 2 logs no candidates: its counts are llama.cpp's own ("acc per pos" in NAME.log)
[ "$mode" = mtp ] && [ "$status" -eq 0 ] && "$PY" -I lab/qwen4_mtp_llama.py drafts "$out"
exit "$status"
