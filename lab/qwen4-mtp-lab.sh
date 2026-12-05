#!/usr/bin/env bash
# The lab's exact main model and its MTP head on a sequence llama.cpp wrote, every step a rig
# job of at most 120 seconds; started again after a stop, it goes on from what is there.
#
#   PY=python bash lab/qwen4-mtp-lab.sh NAME
#
# NAME is a request of a llama.cpp run with the head (results/cache/qwen-mtp/flash-mtp3-pc-a for
# prose and code, flash-mtp3-tool-a for tool): its prompt and reply are NAME-seq.json there.
# Writes NAME-main/ (lab/qwen4.py's pass) and NAME-head.pt (lab/qwen4_mtp.py run), then
# compares the head's drafts with llama.cpp's and counts what our main model accepts.
set -u
name=$1
MAIN=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
M=$MAIN/models/Qwen3.8-Flash-Next-GGUF
MODEL=$M/Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf
C=$MAIN/results/cache/qwen-mtp
run=$C/flash-mtp3-pc-a
[ "$name" = tool ] && run=$C/flash-mtp3-tool-a

rig() { # one rig job; asks again while the turn does not come (exit 75)
    while :; do
        bash "$MAIN/rig.sh" qwen4-mtp-lab 120 "$@"
        status=$?
        [ "$status" -ne 75 ] && return "$status"
    done
}

while [ ! -f "$C/$name-main/logits.npy" ]; do
    rig "$PY" -I lab/qwen4.py run "$MODEL" "$C/$name-seq.json" "$C/$name-main" 105 || exit 1
done
n_prompt=$("$PY" -I -c "import json, sys; print(len(json.load(open(sys.argv[1]))['requests'][sys.argv[2]]['prompt']))" "$run.json" "$name")
rig "$PY" -I lab/qwen4_mtp.py all "$MODEL" "$M/mtp-Qwen3.8-Flash-Next-Q4_0.gguf" "$C/$name-main" "$C/$name-head.pt" "$run" "$name" "$n_prompt"
