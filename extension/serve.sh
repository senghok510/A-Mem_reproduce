# Shared by locomo/run_comparison.sh, evermem/run.sh and adaptive_k/run.sh: starts one vLLM server.
# Source it from the project folder. Needs PORT; MAX_LEN and GPU_MEM are optional. Sets SERVER to the process id.
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

prepare_server() {   # checks the port, loads .env (Hugging Face token) and finds Python.h, which the system Python lacks
    if curl -s --max-time 5 "http://localhost:$PORT/v1/models" >/dev/null 2>&1; then log "ERROR: port $PORT is in use"; return 1; fi
    if [ -f .env ]; then set -a; source .env; set +a; fi
    local header; header="$(find "$(uv python dir)" -path "*/include/python3.12/Python.h" 2>/dev/null | head -1)"
    [ -n "$header" ] || { log "ERROR: Python.h not found; run: uv python install 3.12"; return 1; }
    export CPATH="$(dirname "$header")${CPATH:+:$CPATH}"
}

start_server() {     # model, log file; returns once the server answers
    log "Starting vLLM: $1 (log: $2)"
    CUDA_VISIBLE_DEVICES="${GPU:-0}" .venv/bin/python -m vllm.entrypoints.openai.api_server --model "$1" --port "$PORT" \
        --host 127.0.0.1 --dtype float16 --enforce-eager --gpu-memory-utilization "${GPU_MEM:-0.85}" \
        --max-model-len "${MAX_LEN:-32768}" >> "$2" 2>&1 &
    SERVER=$!
    for _ in $(seq 180); do
        if curl -s --max-time 5 "http://localhost:$PORT/v1/models" >/dev/null 2>&1; then log "vLLM is ready"; return 0; fi
        kill -0 "$SERVER" 2>/dev/null || break
        sleep 5
    done
    log "ERROR: vLLM did not start; see $2"; return 1
}
