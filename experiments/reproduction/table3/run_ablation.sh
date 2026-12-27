#!/usr/bin/env bash
# =============================================================================
# run_ablation.sh: A-Mem ablation (paper Table 3) on Qwen2.5-1.5B, k=10, all 10
# LoCoMo conversations. Runs three versions in one go:
#   full       complete A-Mem
#   no_me      without memory evolution
#   no_lg_me   without link generation and memory evolution
#
# Results are saved per round, so versions of the same round can be compared and rounds
# show how much scores vary between runs. Round 1 is the earlier work: the Table 1 run
# (full) and the first no_lg_me run. This script does round 2 unless ROUND is set.
#
# The paper's ablation uses gpt-4o-mini, so this tests the same claim on another model.
# a_mem/ is not modified. Server settings, prompts, k and option order are those of Table 1.
#
# Usage (from anywhere):
#   experiments/reproduction/table3/run_ablation.sh                  # all three versions
#   VARIANTS="full" experiments/reproduction/table3/run_ablation.sh  # only some of them
#   ROUND=3 experiments/reproduction/table3/run_ablation.sh          # another repeat
#
# Another model (full A-Mem is its Table 1 run, so only the other two versions are needed):
#   MODEL=meta-llama/Llama-3.2-3B-Instruct TAG=llama3.2-3b MAX_LEN=32768 ROUND=1 \
#       VARIANTS="no_lg_me no_me" experiments/reproduction/table3/run_ablation.sh
#
# Resumable: finished conversations are kept in results/reproduction/raw/ablation/ and skipped.
# =============================================================================
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PYTHON="${PYTHON:-$REPO/.venv/bin/python}"
LOGS="$REPO/logs"

MODEL="${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
TAG="${TAG:-qwen2.5-1.5b}"
MAX_LEN="${MAX_LEN:-8192}"          # context limit; use the one of the model's Table 1 run
K=10
ROUND="${ROUND:-2}"
CONVS="${CONVS:-0 1 2 3 4 5 6 7 8 9}"
VARIANTS="${VARIANTS:-full no_me no_lg_me}"
JOBS="${JOBS:-5}"                    # conversations at the same time; 5 use about 32 GB of memory
GPU="${GPU:-0}"
PORT="${PORT:-30000}"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }
die() { log "ERROR: $*"; exit 1; }

[ -x "$PYTHON" ] || die "Python not found: $PYTHON"
for v in $VARIANTS; do
    case "$v" in full|no_lg_me|no_me) ;; *) die "unknown variant: $v (use full, no_me or no_lg_me)";; esac
done
if curl -s --max-time 5 "http://localhost:$PORT/v1/models" >/dev/null 2>&1; then
    die "something is already serving on port $PORT; stop it or set PORT="
fi
mkdir -p "$LOGS"
if [ -f "$REPO/.env" ]; then set -a; source "$REPO/.env"; set +a; fi

# vLLM compiles GPU kernels at startup and needs Python.h, which the system Python lacks. Take the
# headers from uv's Python of the same version, installing it if needed (about 30 MB, outside .venv).
PYVER="$("$PYTHON" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
if ! "$PYTHON" -c 'import os, sys, sysconfig; sys.exit(not os.path.exists(sysconfig.get_path("include") + "/Python.h"))'; then
    command -v uv >/dev/null || die "Python.h is missing and uv is not available to provide it"
    log "Python.h not found: using the headers of uv's Python $PYVER"
    uv python install "$PYVER" || die "could not install uv's Python $PYVER"
    # Look in uv's own folder: `uv python find` returns .venv's Python when .venv is activated.
    HEADER="$(find "$(uv python dir)" -path "*/include/python$PYVER/Python.h" 2>/dev/null | head -1)"
    [ -n "$HEADER" ] || die "no Python.h for Python $PYVER in $(uv python dir)"
    INCLUDE="$(dirname "$HEADER")"
    export CPATH="$INCLUDE${CPATH:+:$CPATH}"
fi

SERVER=""
declare -A job=()   # running conversations: pid -> "variant conversation"
# On exit, stop what this script started and is still running, and nothing else.
cleanup() {
    trap - EXIT INT TERM
    for pid in "${!job[@]}" $SERVER; do kill "$pid" 2>/dev/null || true; done
    wait 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM

log "Starting vLLM: $MODEL (log: logs/vllm_ablation.log)"
CUDA_VISIBLE_DEVICES=$GPU "$PYTHON" -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" --port "$PORT" --host 127.0.0.1 --tensor-parallel-size 1 --trust-remote-code \
    --dtype float16 --enforce-eager --gpu-memory-utilization 0.85 --max-model-len "$MAX_LEN" --seed "$((ROUND - 1))" \
    > "$LOGS/vllm_ablation.log" 2>&1 &
SERVER=$!
for ((waited = 0; ; waited += 5)); do
    curl -s --max-time 5 "http://localhost:$PORT/v1/models" >/dev/null 2>&1 && break
    kill -0 "$SERVER" 2>/dev/null || die "vLLM stopped during startup; see logs/vllm_ablation.log"
    [ "$waited" -lt 900 ] || die "vLLM not ready after 900s; see logs/vllm_ablation.log"
    sleep 5
done
log "vLLM is ready"

LOGTAG=""; [ "$TAG" = "qwen2.5-1.5b" ] || LOGTAG="${TAG}_"
SUFFIX=""; [ "$ROUND" = "1" ] || SUFFIX="_run$ROUND"
failed=""
finish_one() {
    local pid="" rc=0
    wait -n -p pid "${!job[@]}" || rc=$?
    if [ "$rc" = "0" ]; then log "finished: ${job[$pid]}"
    else log "FAILED: ${job[$pid]}"; failed+=" [${job[$pid]}]"; fi
    unset "job[$pid]"
}

for v in $VARIANTS; do
    out="$REPO/results/reproduction/raw/ablation/${TAG}_${v}_k$K$SUFFIX"
    mkdir -p "$out"
    for c in $CONVS; do
        if [ -f "$out/conv_$c.json" ]; then log "already done: $v conversation $c"; continue; fi
        while [ "${#job[@]}" -ge "$JOBS" ]; do finish_one; done
        logfile="logs/ablation_${LOGTAG}${v}${SUFFIX}_conv_$c.log"
        log "started: $v conversation $c (log: $logfile)"
        # Embeddings and metrics run on the CPU, because vLLM holds most of the GPU.
        CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false \
            "$PYTHON" "$REPO/experiments/reproduction/table3/ablation_eval.py" \
            --variant "$v" --model "$MODEL" --conv "$c" --k "$K" --port "$PORT" \
            --work_dir "$REPO/a_mem/cached_memories_ablation_${TAG}_$v$SUFFIX" --output "$out/conv_$c.json" \
            > "$REPO/$logfile" 2>&1 &
        job[$!]="$v conversation $c"
    done
done
while [ "${#job[@]}" -gt 0 ]; do finish_one; done
[ -z "$failed" ] || die "failed:$failed; see their logs, then rerun to resume"

"$PYTHON" "$REPO/analysis/reproduction/table3.py" "$TAG"
log "Done"
