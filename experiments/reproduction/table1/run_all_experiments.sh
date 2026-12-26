#!/usr/bin/env bash
# =============================================================================
# run_all_experiments.sh: A-Mem Table 1 runs with vLLM on one GPU (RTX 4090 24GB).
#
# Adapted from the authors' a_mem/run_all_experiments.sh, which is left unchanged.
# Same flow: start a vLLM server -> wait until ready -> run test_advanced_robust.py
# -> stop the server. Same vLLM settings where they still exist: float16 and
# --enforce-eager. The authors' V0 engine and xFormers attention were removed in
# modern vLLM (V1-only), so those two env vars are no longer set and vLLM chooses
# its own attention backend.
#
# Changes from the original:
#   - paths, Python envs, GPU and ports are variables, not the authors' cluster paths
#   - one virtualenv (.venv) for both A-Mem and vLLM, not a separate vLLM env
#   - each model runs at the k values the paper uses (Table 8), not only the default k=10
#   - one GPU: models run one at a time (or two at once with PAIR=1)
#   - --max-model-len 8192 (as in their run_k_sweep.sh): k=50 prompts can pass 4096
#   - GPT-4 dropped (not in Table 1); OPENAI_MODELS can add it back
#   - results go to results/reproduction/raw/amem_<model>_k<k>.json; Table 1 printed at the end
#   - fixed: a log line was captured into the server PID, so `kill` missed the server
#
# Usage:
#   experiments/reproduction/table1/run_all_experiments.sh              # everything
#   RUN_OPENAI=0 experiments/reproduction/table1/run_all_experiments.sh # local models only
#   RUN_LOCAL=0  experiments/reproduction/table1/run_all_experiments.sh # GPT models only
#   PAIR=1       experiments/reproduction/table1/run_all_experiments.sh # two vLLM servers share the GPU
#
# Finished result files are skipped, so rerunning resumes where it stopped.
# =============================================================================
set -euo pipefail

REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
WORKDIR="$REPO/a_mem"
AMEM_PYTHON="${AMEM_PYTHON:-$REPO/.venv/bin/python}"
VLLM_PYTHON="${VLLM_PYTHON:-$REPO/.venv/bin/python}"
DATASET="data/locomo10.json"
RAW="$REPO/results/reproduction/raw"
LOGS="$REPO/logs"

GPU="${GPU:-0}"
PORT_A="${PORT_A:-30000}"
PORT_B="${PORT_B:-30001}"
PAIR="${PAIR:-0}"
MAX_LEN="${MAX_LEN:-8192}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-900}"
HEALTH_INTERVAL=5

RUN_OPENAI="${RUN_OPENAI:-1}"
RUN_LOCAL="${RUN_LOCAL:-1}"
OPENAI_MODELS="${OPENAI_MODELS:-gpt-4o-mini gpt-4o}"
OPENAI_KS="${OPENAI_KS:-40 50}"

# vLLM models: "<huggingface name> <tag for result files> <k values, from Table 8>"
LLAMA_3B="meta-llama/Llama-3.2-3B-Instruct llama3.2-3b 10,20"
LLAMA_1B="meta-llama/Llama-3.2-1B-Instruct llama3.2-1b 10"
QWEN_3B="Qwen/Qwen2.5-3B-Instruct qwen2.5-3b 10,50"
QWEN_1_5B="Qwen/Qwen2.5-1.5B-Instruct qwen2.5-1.5b 10"

# Log to stderr, so it never mixes into a function's captured output.
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >&2; }

kill_port() {
    local port=$1 pids
    # lsof is absent on some hosts; fall back to matching the server's command line.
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

# Wait until the server answers; give up if it dies or takes too long.
wait_for_server() {
    local port=$1 name=$2 pid=$3 elapsed=0
    log "Waiting for $name on port $port ..."
    while [ "$elapsed" -lt "$HEALTH_TIMEOUT" ]; do
        if curl -s "http://localhost:$port/v1/models" >/dev/null 2>&1; then
            log "$name is ready on port $port (took ${elapsed}s)"
            return 0
        fi
        if ! kill -0 "$pid" 2>/dev/null; then
            log "ERROR: $name exited during startup; see its vLLM log"
            return 1
        fi
        sleep "$HEALTH_INTERVAL"
        elapsed=$((elapsed + HEALTH_INTERVAL))
    done
    log "ERROR: $name not ready on port $port after ${HEALTH_TIMEOUT}s"
    return 1
}

# Wait until the GPU has actually released its memory. A just-killed vLLM server
# can hold GiBs for several seconds, and vLLM's own profiling aborts if free
# memory grows while it measures. Skipped under PAIR=1, where two servers share
# the GPU on purpose.
wait_for_gpu_free() {
    local timeout=${GPU_FREE_TIMEOUT:-180} elapsed=0 used=""
    [ "$PAIR" = "1" ] && return 0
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
    return 0
}

# Starts a vLLM server in the background; prints only its PID.
launch_vllm() {
    local model=$1 port=$2 mem=$3 logfile=$4
    log "Launching vLLM: model=$model port=$port gpu=$GPU mem=$mem"
    CUDA_VISIBLE_DEVICES=$GPU \
        "$VLLM_PYTHON" -m vllm.entrypoints.openai.api_server \
        --model "$model" \
        --port "$port" \
        --host 127.0.0.1 \
        --tensor-parallel-size 1 \
        --trust-remote-code \
        --dtype float16 \
        --enforce-eager \
        --gpu-memory-utilization "$mem" \
        --max-model-len "$MAX_LEN" \
        > "$logfile" 2>&1 &
    echo $!
}

# One A-Mem evaluation. Skips if the result file exists.
run_eval() {
    local backend=$1 model=$2 tag=$3 k=$4 port=$5
    local out="$RAW/amem_${tag}_k${k}.json"
    if [ -f "$out" ]; then
        log "Skip $tag k=$k: $out exists"
        return 0
    fi
    log "Starting eval: $model ($backend) k=$k"
    (cd "$WORKDIR" && CUDA_VISIBLE_DEVICES=$GPU "$AMEM_PYTHON" test_advanced_robust.py \
        --backend "$backend" \
        --model "$model" \
        --dataset "$DATASET" \
        --output "$out" \
        --retrieve_k "$k" \
        --seed 42 \
        --sglang_port "$port") > "$LOGS/amem_${tag}_k${k}.log" 2>&1 \
        || { log "WARNING: eval failed: $tag k=$k (see $LOGS/amem_${tag}_k${k}.log)"; return 1; }
    log "Finished eval: $out"
}

# Serve one model, run all its k values (the first builds the memory cache), stop it.
serve_and_eval() {
    local spec=$1 port=$2 mem=$3 name tag ks pid k
    read -r name tag ks <<< "$spec"
    local missing=0
    for k in ${ks//,/ }; do [ -f "$RAW/amem_${tag}_k${k}.json" ] || missing=1; done
    if [ "$missing" = "0" ]; then
        log "Skip $tag: all its results exist"
        return 0
    fi
    kill_port "$port"
    wait_for_gpu_free
    pid=$(launch_vllm "$name" "$port" "$mem" "$LOGS/vllm_${tag}.log")
    if wait_for_server "$port" "$tag" "$pid"; then
        for k in ${ks//,/ }; do
            run_eval vllm "$name" "$tag" "$k" "$port" || true
        done
    fi
    log "Stopping vLLM for $tag"
    kill "$pid" 2>/dev/null || true
    sleep 3
    kill_port "$port"
}

# Two models: together on the GPU (PAIR=1) or one after the other.
run_pair() {
    local spec_a=$1 spec_b=$2
    if [ "$PAIR" = "1" ]; then
        # 0.42 of 24GB each; leaves room for the two eval processes' embedding model.
        serve_and_eval "$spec_a" "$PORT_A" 0.42 &
        local pid_a=$!
        sleep 60   # stagger startups so each server measures free memory correctly
        serve_and_eval "$spec_b" "$PORT_B" 0.42 &
        local pid_b=$!
        wait "$pid_a" || true
        wait "$pid_b" || true
    else
        serve_and_eval "$spec_a" "$PORT_A" 0.85
        serve_and_eval "$spec_b" "$PORT_A" 0.85
    fi
}

# =============================================================================
mkdir -p "$RAW" "$LOGS"
if [ -f "$REPO/.env" ]; then set -a; source "$REPO/.env"; set +a; fi

[ -x "$AMEM_PYTHON" ] || { log "ERROR: A-Mem Python not found: $AMEM_PYTHON"; exit 1; }
if [ "$RUN_LOCAL" = "1" ]; then
    [ -x "$VLLM_PYTHON" ] || { log "ERROR: vLLM Python not found: $VLLM_PYTHON"; exit 1; }
fi

OPENAI_PIDS=()
if [ "$RUN_OPENAI" = "1" ]; then
    if [ -z "${OPENAI_API_KEY:-}" ]; then
        log "OPENAI_API_KEY not set: skipping GPT models"
    else
        log "=== OpenAI models: $OPENAI_MODELS (k = $OPENAI_KS), in the background ==="
        for m in $OPENAI_MODELS; do
            ( for k in $OPENAI_KS; do run_eval openai "$m" "$m" "$k" "$PORT_A" || true; done ) &
            OPENAI_PIDS+=($!)
        done
    fi
fi

if [ "$RUN_LOCAL" = "1" ]; then
    log "=== Llama models ==="
    run_pair "$LLAMA_3B" "$LLAMA_1B"
    log "=== Qwen models ==="
    run_pair "$QWEN_3B" "$QWEN_1_5B"
fi

if [ "${#OPENAI_PIDS[@]}" -gt 0 ]; then
    log "=== Waiting for OpenAI models ==="
    for p in "${OPENAI_PIDS[@]}"; do wait "$p" || true; done
fi

log "=== All runs done ==="
"$AMEM_PYTHON" "$REPO/analysis/reproduction/table1.py"
