#!/usr/bin/env bash
# A scripted session of Claude Code's shape against `engine serve` (lab/session.py), in one rig job of 170 s,
# the server started with the flags chat.sh gives the word: qwen (never waiting) or qwen-exact.
#
#   [PY=python] [WHO=name] bash lab/session.sh qwen|qwen-exact session|short|cases|think OUT [ENGINE.exe [SERVER FLAGS]]
#
# Prints the report and writes OUT.txt, OUT.json (every request's row and the conversation) and OUT.server.log.
# Run from the repository's root; ENGINE.exe is its build unless named; what follows it goes to
# `engine serve` after the launchers' flags (--moves 8, say), and the environment reaches the server too (KEYHOLE_TURNS=1).
set -u
MAIN=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
case ${1:-} in
    qwen) fast="--no-wait 0" ;;
    qwen-exact) fast= ;;
    *) sed -n '2,8p' "$0" >&2; exit 64 ;;
esac
# The warm-up: the cache's file, or its tracked twin in a tree that has no cache.
warm="$MAIN/results/cache/qwen-engine/warm-wiki-1200.bin"; [ -f "$warm" ] || warm="$MAIN/engine/fixtures/qwen-warm-wiki-1200.bin"
# Exit 75: the rig was not ours within 4 minutes; asking again at once keeps our place.
until bash "$MAIN/rig.sh" "${WHO:-session}" 170 "${PY:-$MAIN/.venv/Scripts/python}" -I lab/session.py "$2" "${4:-engine/target/release/keyhole-engine.exe}" "$3" \
    "$MAIN/models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf" "$warm" \
    --ctx 32768 --ram-gb 24 $fast "${@:5}"; [ $? -ne 75 ]; do :; done
