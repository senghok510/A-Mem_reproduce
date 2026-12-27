#!/usr/bin/env bash
# =============================================================================
# run_llama3b_parallel.sh: the missing Table 1 model, Llama-3.2-3B, five conversations at a time.
#
# Same evaluation as run_all_experiments.sh (authors' code unmodified, k=10 and k=20 from the paper's
# Table 8), but conversations run in parallel, as in table3/run_ablation.sh. Each conversation has its
# own memory, so this changes the runtime only. The context limit is 32768 instead of 8192, so that
# long prompts are not rejected.
#
# Needs HF_TOKEN in .env, from an account that accepted Meta's Llama 3.2 licence.
# Usage, from anywhere:  experiments/reproduction/table1/run_llama3b_parallel.sh
# Also used by run_qwen3b_opendom.sh, which sets MODEL, TAG, KS and CATEGORIES.
# Resumable: finished conversations are kept in results/reproduction/raw/parallel/ and skipped.
# =============================================================================
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PYTHON="${PYTHON:-$REPO/.venv/bin/python}"
LOGS="$REPO/logs"
MODEL="${MODEL:-meta-llama/Llama-3.2-3B-Instruct}"
TAG="${TAG:-llama3.2-3b}"
KS="${KS:-10 20}"
CATEGORIES="${CATEGORIES:-}"         # e.g. "3" for OpenDom only; empty: all questions
CONVS="${CONVS:-0 1 2 3 4 5 6 7 8 9}"
JOBS="${JOBS:-5}"                    # 5 conversations use about 32 GB of memory
PORT="${PORT:-30000}"
PARTS="$REPO/results/reproduction/raw/parallel"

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
declare -A job=()   # running conversations: pid -> conversation
cleanup() {
    trap - EXIT INT TERM
    for pid in "${!job[@]}" $SERVER; do pkill -P "$pid" 2>/dev/null || true; kill "$pid" 2>/dev/null || true; done
    wait 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM

log "Starting vLLM: $MODEL (log: logs/vllm_$TAG.log)"
CUDA_VISIBLE_DEVICES="${GPU:-0}" "$PYTHON" -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" --port "$PORT" --host 127.0.0.1 --tensor-parallel-size 1 --trust-remote-code \
    --dtype float16 --enforce-eager --gpu-memory-utilization 0.85 --max-model-len 32768 \
    > "$LOGS/vllm_$TAG.log" 2>&1 &
SERVER=$!
for ((waited = 0; ; waited += 5)); do
    curl -s --max-time 5 "http://localhost:$PORT/v1/models" >/dev/null 2>&1 && break
    kill -0 "$SERVER" 2>/dev/null || die "vLLM stopped during startup; see logs/vllm_$TAG.log"
    [ "$waited" -lt 1800 ] || die "vLLM not ready after 1800s; see logs/vllm_$TAG.log"
    sleep 5
done
log "vLLM is ready"

# One conversation: the first k builds the memory, the next k reuses it. Embeddings and metrics run on the CPU.
one_conv() {
    local c=$1 k
    for k in $KS; do
        [ -f "$PARTS/${TAG}_k$k/conv_$c.json" ] && continue
        CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false \
            "$PYTHON" "$REPO/experiments/reproduction/table3/ablation_eval.py" \
            --variant full --model "$MODEL" --conv "$c" --k "$k" --port "$PORT" \
            ${CATEGORIES:+--categories $CATEGORIES} \
            --work_dir "$REPO/a_mem/cached_memories_table1_$TAG" --output "$PARTS/${TAG}_k$k/conv_$c.json" \
            > "$LOGS/table1_${TAG}_k${k}_conv_$c.log" 2>&1 || return 1
        log "finished: conversation $c, k=$k"
    done
}
failed=""
finish_one() {
    local pid="" rc=0
    wait -n -p pid "${!job[@]}" || rc=$?
    [ "$rc" = "0" ] || { log "FAILED: conversation ${job[$pid]}"; failed+=" ${job[$pid]}"; }
    unset "job[$pid]"
}
for k in $KS; do mkdir -p "$PARTS/${TAG}_k$k"; done
for c in $CONVS; do
    while [ "${#job[@]}" -ge "$JOBS" ]; do finish_one; done
    log "started: conversation $c (logs/table1_${TAG}_k*_conv_$c.log)"
    one_conv "$c" &
    job[$!]=$c
done
while [ "${#job[@]}" -gt 0 ]; do finish_one; done
[ -z "$failed" ] || die "failed conversations:$failed; see their logs, then rerun to resume"

for k in $KS; do
    "$PYTHON" "$REPO/analysis/reproduction/merge_conversations.py" \
        "$PARTS/${TAG}_k$k" "$REPO/results/reproduction/raw/amem_${TAG}_k$k.json"
done
"$PYTHON" "$REPO/analysis/reproduction/table1.py"
log "Done"
