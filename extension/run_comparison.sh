#!/usr/bin/env bash
# =============================================================================
# run_comparison.sh: the Table 1 task with Llama-3.2-1B, once per retrieval version.
#
# "original" runs first and builds the memories; the other versions answer from the same memories.
# Settings of each version: experiments/configs/graph_retrieval.yaml.
#
# Usage, from anywhere:  extension/run_comparison.sh
#   VERSIONS="graph_tuned" extension/run_comparison.sh     # only some versions (memories must exist)
# Resumable: finished conversations are kept in results/extension/raw/ and skipped.
# =============================================================================
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-$REPO/.venv/bin/python}"
MODEL="${MODEL:-meta-llama/Llama-3.2-1B-Instruct}"
TAG="${TAG:-llama3.2-1b}"
VERSIONS="${VERSIONS:-original graph_tuned graph_tuned_k20 original_cut graph_spec}"
CONVS="${CONVS:-0 1 2 3 4 5 6 7 8 9}"
JOBS="${JOBS:-5}"                    # 5 conversations use about 32 GB of memory
PORT="${PORT:-30000}"
LOGS="$REPO/logs/extension"
WORK="$REPO/a_mem/cached_memories_extension_$TAG"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }
die() { log "ERROR: $*"; exit 1; }
if curl -s --max-time 5 "http://localhost:$PORT/v1/models" >/dev/null 2>&1; then die "port $PORT is in use"; fi
mkdir -p "$LOGS"
if [ -f "$REPO/.env" ]; then set -a; source "$REPO/.env"; set +a; fi

# vLLM needs Python.h, which the system Python lacks: use the headers of uv's Python 3.12
HEADER="$(find "$(uv python dir)" -path "*/include/python3.12/Python.h" 2>/dev/null | head -1)"
[ -n "$HEADER" ] || die "Python.h not found; run: uv python install 3.12"
export CPATH="$(dirname "$HEADER")${CPATH:+:$CPATH}"

SERVER=""
declare -A job=()   # running conversations: pid -> "version conversation"
cleanup() {
    trap - EXIT INT TERM
    for pid in "${!job[@]}" $SERVER; do kill "$pid" 2>/dev/null || true; done
    wait 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM

log "Starting vLLM: $MODEL (log: logs/extension/vllm_$TAG.log)"
CUDA_VISIBLE_DEVICES="${GPU:-0}" "$PYTHON" -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" --port "$PORT" --host 127.0.0.1 --tensor-parallel-size 1 --trust-remote-code \
    --dtype float16 --enforce-eager --gpu-memory-utilization 0.85 --max-model-len 32768 \
    > "$LOGS/vllm_$TAG.log" 2>&1 &
SERVER=$!
for ((waited = 0; ; waited += 5)); do
    curl -s --max-time 5 "http://localhost:$PORT/v1/models" >/dev/null 2>&1 && break
    kill -0 "$SERVER" 2>/dev/null || die "vLLM stopped during startup; see logs/extension/vllm_$TAG.log"
    [ "$waited" -lt 900 ] || die "vLLM not ready after 900s"
    sleep 5
done
log "vLLM is ready"

failed=""
finish_one() {
    local pid="" rc=0
    wait -n -p pid "${!job[@]}" || rc=$?
    if [ "$rc" = "0" ]; then log "finished: ${job[$pid]}"
    else log "FAILED: ${job[$pid]}"; failed+=" [${job[$pid]}]"; fi
    unset "job[$pid]"
}
for v in $VERSIONS; do
    out="$REPO/results/extension/raw/${TAG}_$v"
    mkdir -p "$out"
    for c in $CONVS; do
        if [ -f "$out/conv_$c.json" ]; then log "already done: $v conversation $c"; continue; fi
        while [ "${#job[@]}" -ge "$JOBS" ]; do finish_one; done
        log "started: $v conversation $c"
        CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false \
            "$PYTHON" "$REPO/extension/run_eval.py" --version "$v" --model "$MODEL" --conv "$c" --port "$PORT" \
            --work_dir "$WORK" --output "$out/conv_$c.json" > "$LOGS/${TAG}_${v}_conv_$c.log" 2>&1 &
        job[$!]="$v conversation $c"
    done
    # finish a version before the next one: the others need the memories that "original" builds
    while [ "${#job[@]}" -gt 0 ]; do finish_one; done
    [ -z "$failed" ] || die "failed:$failed; see logs/extension/, then rerun to resume"
done
log "Done"
