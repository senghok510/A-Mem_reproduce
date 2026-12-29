#!/usr/bin/env bash
# =============================================================================
# run_qwen3b_k50.sh: re-run ONLY Qwen2.5-3B-Instruct at k=50, with a context
# window big enough for what k=50 actually retrieves.
#
# Why this script exists
# ----------------------
# The first k=50 run (results/reproduction/raw/amem_qwen2.5-3b_k50.json, 2026-12-09) is not a
# measurement: 1900 of 1986 answers came back empty and every category collapsed
# to ~1% F1. The cause was --max-model-len 8192. vLLM logged the overflow 7600
# times but A-Mem absorbs a failed completion into llm_failures and scores the
# empty string, so the run still produced a plausible-looking result file.
#
# k=50 contexts are far larger than k=10 ones because find_related_memories_raw
# emits each of the k seed memories AND up to k+1 of its linked neighbours
# (memory_layer_robust.py:444-475), so the block count grows ~quadratically in k.
# Measured over all 1986 questions of the failed run (from its "Raw Context:"
# records, tokenised with the Qwen2.5 tokenizer at 4.12 chars/token):
#
#     min   22,505 chars   ~ 5,462 tokens
#     mean  48,107 chars   ~11,677 tokens
#     max   82,213 chars   ~19,955 tokens
#
# Plus the prompt wrapper and --max_tokens 1000 of generation, the longest
# request needs ~21,100 tokens. 16384 would still truncate the tail of the
# distribution, so the default here is 32768 -- which is also Qwen2.5's native
# context length, so no RoPE scaling is involved.
#
# Memory on the 15.4 GiB A2: 6.2 GiB of fp16 weights, 0.85 utilisation leaves
# ~6.5 GiB of KV cache, and Qwen2.5-3B spends 36 KiB/token (36 layers x 2 KV
# heads x 128 dim x 2 x fp16) -- about 180k tokens of cache, so a 32k window fits
# with room to spare.
#
# This is a QA-only re-run: all 10 memory caches already exist and are reused, so
# it costs roughly 3-5 h rather than the ~17 h a rebuild would take.
#
# Usage:
#   experiments/reproduction/table1/run_qwen3b_k50.sh                 # archive the broken file, re-run
#   MAX_LEN=24576 experiments/reproduction/table1/run_qwen3b_k50.sh   # tighter window
#   GPU=1 PORT=30010 experiments/reproduction/table1/run_qwen3b_k50.sh
#   FORCE=1 experiments/reproduction/table1/run_qwen3b_k50.sh         # archive even a healthy result
#   DRY_RUN=1 experiments/reproduction/table1/run_qwen3b_k50.sh       # preflight checks only
#
# An existing result file is moved to results/reproduction/raw/attic/, never deleted.
# =============================================================================
set -euo pipefail

REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
WORKDIR="$REPO/a_mem"
AMEM_PYTHON="${AMEM_PYTHON:-$REPO/.venv/bin/python}"
VLLM_PYTHON="${VLLM_PYTHON:-$REPO/.venv/bin/python}"
DATASET="data/locomo10.json"
RAW="$REPO/results/reproduction/raw"
ATTIC="$RAW/attic"
LOGS="$REPO/logs"

MODEL="Qwen/Qwen2.5-3B-Instruct"
TAG="qwen2.5-3b"
K="${K:-50}"

GPU="${GPU:-0}"
PORT="${PORT:-30000}"
MAX_LEN="${MAX_LEN:-32768}"          # see the measurement above
GPU_MEM="${GPU_MEM:-0.85}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-900}"
HEALTH_INTERVAL=5
FORCE="${FORCE:-0}"
DRY_RUN="${DRY_RUN:-0}"

# A run that lost this share of its answers is not a measurement.
FAILURE_LIMIT=10                     # percent

OUT="$RAW/amem_${TAG}_k${K}.json"
EVAL_LOG="$LOGS/amem_${TAG}_k${K}.log"
VLLM_LOG="$LOGS/vllm_${TAG}_k${K}.log"
CACHE_DIR="$WORKDIR/cached_memories_robust_vllm_${MODEL}"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >&2; }
die() { log "ERROR: $*"; exit 1; }

kill_port() {
    local port=$1 pids
    if command -v lsof >/dev/null 2>&1; then
        pids=$(lsof -ti :"$port" 2>/dev/null || true)
    else
        pids=$(pgrep -f "vllm.entrypoints.openai.api_server.*--port $port" 2>/dev/null || true)
    fi
    if [ -n "$pids" ]; then
        log "Killing processes on port $port: $pids"
        echo "$pids" | xargs kill -9 2>/dev/null || true
        sleep 2
    fi
}

wait_for_gpu_free() {
    local timeout=${GPU_FREE_TIMEOUT:-180} elapsed=0 used=""
    while [ "$elapsed" -lt "$timeout" ]; do
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
               -i "$GPU" 2>/dev/null | head -1 | tr -cd '0-9')
        if [ -n "$used" ] && [ "$used" -lt 500 ]; then
            [ "$elapsed" -gt 0 ] && log "GPU $GPU released its memory after ${elapsed}s"
            return 0
        fi
        sleep 5
        elapsed=$((elapsed + 5))
    done
    log "WARNING: GPU $GPU still holds ${used:-?} MiB after ${timeout}s; launching anyway"
}

wait_for_server() {
    local pid=$1 elapsed=0
    log "Waiting for $TAG on port $PORT ..."
    while [ "$elapsed" -lt "$HEALTH_TIMEOUT" ]; do
        if curl -s "http://localhost:$PORT/v1/models" >/dev/null 2>&1; then
            log "$TAG is ready on port $PORT (took ${elapsed}s)"
            return 0
        fi
        kill -0 "$pid" 2>/dev/null || { log "ERROR: server exited during startup; see $VLLM_LOG"; return 1; }
        sleep "$HEALTH_INTERVAL"
        elapsed=$((elapsed + HEALTH_INTERVAL))
    done
    log "ERROR: server not ready after ${HEALTH_TIMEOUT}s"
    return 1
}

# Report a result file's answer-failure rate, as an integer percent.
failure_pct() {
    "$AMEM_PYTHON" - "$1" <<'PY' 2>/dev/null || echo 100
import json, sys
d = json.load(open(sys.argv[1]))
total = d.get("total_questions") or 0
bad = (d.get("llm_failures") or {}).get("answer", 0)
print(int(round(100 * bad / total)) if total else 100)
PY
}

# =============================================================================
mkdir -p "$RAW" "$LOGS"
[ -f "$REPO/.env" ] && { set -a; source "$REPO/.env"; set +a; }

[ -x "$AMEM_PYTHON" ] || die "A-Mem Python not found: $AMEM_PYTHON"
[ -x "$VLLM_PYTHON" ] || die "vLLM Python not found: $VLLM_PYTHON"
[ -f "$WORKDIR/$DATASET" ] || die "dataset not found: $WORKDIR/$DATASET"

# --- preflight: memory caches ------------------------------------------------
# k is not part of the cache directory name, so the k=10 run's memories are
# reused here and only the QA phase repeats. Without them this becomes a ~17 h
# rebuild instead of a ~4 h re-score.
n_cache=$(ls "$CACHE_DIR"/memory_cache_sample_*.pkl 2>/dev/null | wc -l)
if [ "$n_cache" -eq 10 ]; then
    log "Memory caches: 10/10 present -> QA-only re-run (~3-5 h)"
else
    log "WARNING: only $n_cache/10 memory caches in $CACHE_DIR"
    log "WARNING: missing samples will be REBUILT -- expect ~17 h, not ~4 h"
fi

# --- preflight: existing result file -----------------------------------------
if [ -f "$OUT" ]; then
    pct=$(failure_pct "$OUT")
    log "Existing result: $OUT (${pct}% of answers failed)"
    if [ "$pct" -lt "$FAILURE_LIMIT" ] && [ "$FORCE" != "1" ]; then
        die "that run looks healthy (<${FAILURE_LIMIT}% failures). Re-run anyway with FORCE=1."
    fi
    stamp=$(date -r "$OUT" '+%Y%m%d-%H%M%S' 2>/dev/null || date '+%Y%m%d-%H%M%S')
    mkdir -p "$ATTIC"
    archived="$ATTIC/amem_${TAG}_k${K}.${stamp}.fail${pct}pct.json"
    if [ "$DRY_RUN" = "1" ]; then
        log "DRY_RUN: would archive -> $archived"
    else
        mv "$OUT" "$archived"
        log "Archived broken result -> $archived"
    fi
    if [ -f "$EVAL_LOG" ]; then
        if [ "$DRY_RUN" = "1" ]; then
            log "DRY_RUN: would archive log -> $ATTIC/$(basename "$EVAL_LOG").${stamp}"
        else
            mv "$EVAL_LOG" "$ATTIC/$(basename "$EVAL_LOG").${stamp}"
            log "Archived old eval log (it was $(du -h "$ATTIC/$(basename "$EVAL_LOG").${stamp}" | cut -f1))"
        fi
    fi
fi

log "Plan: $MODEL  k=$K  --max-model-len $MAX_LEN  gpu=$GPU  port=$PORT"
[ "$DRY_RUN" = "1" ] && { log "DRY_RUN: preflight only, stopping here."; exit 0; }

# --- serve -------------------------------------------------------------------
cleanup() { log "Stopping vLLM"; kill "${SERVER_PID:-}" 2>/dev/null || true; sleep 3; kill_port "$PORT"; }
trap cleanup EXIT INT TERM

kill_port "$PORT"
wait_for_gpu_free

log "Launching vLLM: $MODEL port=$PORT max_model_len=$MAX_LEN mem=$GPU_MEM"
CUDA_VISIBLE_DEVICES=$GPU \
    "$VLLM_PYTHON" -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" \
    --port "$PORT" \
    --host 127.0.0.1 \
    --tensor-parallel-size 1 \
    --trust-remote-code \
    --dtype float16 \
    --enforce-eager \
    --gpu-memory-utilization "$GPU_MEM" \
    --max-model-len "$MAX_LEN" \
    > "$VLLM_LOG" 2>&1 &
SERVER_PID=$!

wait_for_server "$SERVER_PID" || die "vLLM did not come up; see $VLLM_LOG"

# --- evaluate ----------------------------------------------------------------
log "Starting eval: $TAG k=$K (log: $EVAL_LOG)"
started=$(date +%s)
set +e
(cd "$WORKDIR" && CUDA_VISIBLE_DEVICES=$GPU "$AMEM_PYTHON" test_advanced_robust.py \
    --backend vllm \
    --model "$MODEL" \
    --dataset "$DATASET" \
    --output "$OUT" \
    --retrieve_k "$K" \
    --seed 42 \
    --sglang_port "$PORT") > "$EVAL_LOG" 2>&1
rc=$?
set -e
elapsed=$(( $(date +%s) - started ))
log "Eval exited rc=$rc after $((elapsed / 3600))h $(((elapsed % 3600) / 60))m"

# --- health report -----------------------------------------------------------
overflow=$(LC_ALL=C grep -ac "maximum context length" "$EVAL_LOG" 2>/dev/null || true)
log "Context-overflow errors in this run: ${overflow:-0}  (the 8192 run had 7600)"
if [ "${overflow:-0}" -gt 0 ]; then
    log "WARNING: still overflowing at --max-model-len $MAX_LEN; raise MAX_LEN and re-run"
fi

if [ -f "$OUT" ]; then
    pct=$(failure_pct "$OUT")
    log "Answer-failure rate: ${pct}%"
    if [ "$pct" -ge "$FAILURE_LIMIT" ]; then
        log "WARNING: $OUT is still not a usable measurement"
    else
        log "Result looks healthy: $OUT"
        "$AMEM_PYTHON" "$REPO/analysis/reproduction/table1.py" || true
        "$AMEM_PYTHON" "$REPO/plots/locomo/reproduction/table1/plot_table1.py" || true
    fi
else
    log "WARNING: no result file was written (a killed run loses predictions but keeps its caches)"
fi

log "Done."
