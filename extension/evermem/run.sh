#!/usr/bin/env bash
# =============================================================================
# run.sh: EverMemBench with A-Mem. Builds the memories of the 5 projects in parallel, then answers the questions.
#
# Usage, from anywhere:  extension/evermem/run.sh
#   LIMIT=5000 extension/evermem/run.sh       # continues the same memories up to 5,000 messages per project
# Resumable: memories are saved every 25 messages, and finished answer files are skipped.
# Progress:  tail -qn1 logs/evermem/build_*.log
# =============================================================================
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$REPO"
PY=.venv/bin/python
MODEL="${MODEL:-meta-llama/Llama-3.2-3B-Instruct}"
TAG="${TAG:-llama3.2-3b}"
LIMIT="${LIMIT:-2500}"
VERSIONS="${VERSIONS:-original graph_tuned no_graph}"
PROJECTS="${PROJECTS:-01 02 03 04 05}"
PORT="${PORT:-30000}"
WORK="a_mem/cached_memories_evermem_$TAG"; LOGS="logs/evermem"; OUT="results/extension/evermem/${TAG}_n$LIMIT"
mkdir -p "$WORK" "$LOGS" "$OUT"
source extension/serve.sh
prepare_server || exit 1

SERVER=""
stop() { trap - EXIT INT TERM; kill $(jobs -p) 2>/dev/null; wait 2>/dev/null; }
trap stop EXIT; trap 'exit 130' INT TERM
serve() {     # a retry first stops the old server
    if [ -n "$SERVER" ]; then kill "$SERVER" 2>/dev/null; wait "$SERVER" 2>/dev/null; sleep 20; fi
    start_server "$MODEL" "$LOGS/vllm_$TAG.log"
}
each() {      # script, log name, extra arguments ({P} = project): one process per project; fails if one fails
    local script="$1" name="$2" pids=() p rc=0; shift 2
    for p in $PROJECTS; do
        CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false $PY -m "extension.evermem.$script" \
            --project "$p" --limit "$LIMIT" --model "$MODEL" --port "$PORT" "${@//\{P\}/$p}" >> "$LOGS/${name}_${TAG}_$p.log" 2>&1 &
        pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p" || rc=1; done
    return $rc
}
for try in 1 2 3; do    # a stopped server or a crash: restart the server and continue from the last save
    serve || continue
    log "building memories, $LIMIT messages per project (try $try)"
    each build build --work_dir "$WORK" || { log "building stopped early"; continue; }
    log "answering: $VERSIONS"
    each answer answer --memory "$WORK/project_{P}_n$LIMIT.pkl" --versions $VERSIONS --output_dir "$OUT" || { log "answering stopped early"; continue; }
    log "Done"; exit 0
done
log "FAILED after 3 tries"; exit 1
