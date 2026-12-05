#!/usr/bin/env bash
# The MTP head's check file for one text, every step a rig job of at most 120 seconds; started
# again after a stop, it goes on from what is there.
#
#   PY=python bash lab/qwen4-mtp-check.sh NAME [MAIN_STATE]
#
# NAME is prose or code: llama.cpp's prompt and reply with the head (results/cache/qwen-mtp/NAME-seq.json,
# from flash-mtp3-pc-a). Makes the exact pass with today's lab/qwen4.py in NAME-main-r32/ unless
# MAIN_STATE names another finished pass, then the head on it (NAME-head-r32.pt, or the state's
# name with -head.pt) and the check file mtp-check-NAME.bin (or the state's name with .bin).
set -u
name=$1
MAIN=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
M=$MAIN/models/Qwen3.8-Flash-Next-GGUF
MODEL=$M/Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf
C=$MAIN/results/cache/qwen-mtp
state=${2:-$C/$name-main-r32}
out=$C/$name-head-r32.pt check=$C/mtp-check-$name.bin
[ $# -ge 2 ] && out=$state-head.pt check=$state.bin

rig() { # one rig job; asks again while the turn does not come (exit 75)
    while :; do
        bash "$MAIN/rig.sh" qwen4-mtp-check 120 "$@"
        status=$?
        [ "$status" -ne 75 ] && return "$status"
    done
}

while [ ! -f "$state/logits.npy" ]; do
    rig "$PY" -I lab/qwen4.py run "$MODEL" "$C/$name-seq.json" "$state" 105 || exit 1
done
first=$("$PY" -I -c "import json, sys; print(len(json.load(open(sys.argv[1]))['requests'][sys.argv[2]]['prompt']))" "$C/flash-mtp3-pc-a.json" "$name")
[ -f "$check" ] || rig "$PY" -I lab/qwen4_mtp.py check "$MODEL" "$M/mtp-Qwen3.8-Flash-Next-Q4_0.gguf" "$state" "$out" "$check" "$first" || exit 1
"$PY" -I lab/qwen4_mtp_check.py accept "$check"
