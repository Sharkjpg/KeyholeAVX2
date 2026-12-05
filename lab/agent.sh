#!/usr/bin/env bash
# Runs the agent yardstick (lab/agent.py) over every task of TASKS.json as rig jobs of at most 180
# seconds. Each job starts `engine serve`, does the tasks it can finish within 165 seconds, stops the
# server and appends one record per task to OUT.jsonl; the next job goes on from the first task not yet
# done. Started again after a stop, it goes on.
#
#   PY=python [WHO=name] bash lab/agent.sh MODEL.gguf WARM.bin TASKS.json OUT.jsonl [ENGINE FLAGS...]
#
# An exact run of gpt-oss-120b that is to repeat gets --still (results/README.md: experts otherwise move
# into VRAM by use, and the sums come out in another order). Never waiting (--no-wait 0), the driver's
# keyhole_restart puts RAM and VRAM back before every task instead.
#
# Also writes OUT.jsonl.log (what each job printed) and OUT.jsonl.server.log (the server's lines). Run
# from the root of a worktree with the engine built. The jobs go through the main checkout's rig.sh
# under the name WHO (default agent), which keeps everyone's place in one queue.
set -u
model=$1 warm=$2 tasks=$3 out=$4
shift 4
MAIN=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
job=0
while left=$("$PY" lab/agent.py left "$tasks" "$out") && [ "$left" -gt 0 ]; do
    bash "$MAIN/rig.sh" "${WHO:-agent}" 180 "$PY" lab/agent.py job engine/target/release/keyhole-engine.exe "$model" "$warm" "$tasks" "$out" 165 "$@" 2>&1 | tee -a "$out.log"
    status=${PIPESTATUS[0]}
    echo "job $job: exit $status" | tee -a "$out.log" # 124: the rig's time limit stopped it
    [ "$status" -eq 75 ] && continue # not our turn within 4 minutes: ask again at once, which keeps our place
    if [ "$("$PY" lab/agent.py left "$tasks" "$out")" -ge "$left" ]; then
        echo "job $job (exit $status) finished no task: stopping" | tee -a "$out.log" >&2
        exit 1
    fi
    job=$((job + 1))
done
echo "all tasks done: $out" | tee -a "$out.log"
