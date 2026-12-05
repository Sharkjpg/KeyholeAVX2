#!/usr/bin/env bash
# Sends yardstick tasks to `engine serve` (lab/tasks.py chat) as rig jobs of at most 170 seconds: each
# job starts the server with the arguments given, sends the requests it can finish within 160 seconds
# (tasks IDS at each of EFFORTS, by effort, then task), stops the server and appends one record per
# request to OUT.jsonl; the next job goes on from the first not yet sent. Started again, it goes on.
#
#   PY=python [WHO=name] bash lab/serve-tasks.sh TASKS.json IDS EFFORTS OUT.jsonl MODEL WARM [SERVER FLAGS...]
#   e.g. ... C/dev.json 0,2,3,4,5 low,medium,high C/serve5-flash-exact.jsonl $MFLASH $WARMQ --ctx 32768
#
# Also writes OUT.jsonl.log (what each job printed) and OUT.jsonl.server.log (the server's lines).
# Score with `lab/tasks.py chat-score`. Run from the repository's root with the engine built (ENGINE=EXE: another build).
set -u
tasks=$1 ids=$2 efforts=$3 out=$4
shift 4
MAIN=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
job=0
while left=$("$PY" -I lab/tasks.py chat-left "$tasks" "$ids" "$efforts" "$out") && [ "$left" -gt 0 ]; do
    bash "$MAIN/rig.sh" "${WHO:-quality}" 170 "$PY" -I lab/tasks.py chat "${ENGINE:-engine/target/release/keyhole-engine.exe}" "$tasks" "$ids" "$efforts" "$out" 160 "$@" 2>&1 | tee -a "$out.log"
    status=${PIPESTATUS[0]}
    echo "job $job: exit $status" | tee -a "$out.log" # 124: the rig's time limit stopped it
    [ "$status" -eq 75 ] && continue # not our turn within 4 minutes: ask again at once, which keeps our place
    if [ "$("$PY" -I lab/tasks.py chat-left "$tasks" "$ids" "$efforts" "$out")" -ge "$left" ]; then
        echo "job $job (exit $status) sent no request to the end: stopping" | tee -a "$out.log" >&2
        exit 1
    fi
    job=$((job + 1))
done
echo "all requests done: $out" | tee -a "$out.log"
