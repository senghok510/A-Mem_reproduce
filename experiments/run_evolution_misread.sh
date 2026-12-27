#!/usr/bin/env bash
# Counts how often A-Mem misreads the model's evolution decision (see analysis/evolution_misread.py).
# Starts its own vLLM server with the ablation's settings and stops it afterwards.
# Needs the memories of the ablation's full A-Mem run (round 2). Usage, from anywhere:
#   experiments/run_evolution_misread.sh
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$REPO/.venv/bin/python"
MODEL="Qwen/Qwen2.5-1.5B-Instruct"
PORT="${PORT:-30000}"
CACHE="$REPO/a_mem/cached_memories_ablation_qwen2.5-1.5b_full_run2/cached_memories_robust_vllm_$MODEL"
die() { echo "ERROR: $*"; exit 1; }

[ -d "$CACHE" ] || die "memories not found: $CACHE"
if curl -s --max-time 5 "http://localhost:$PORT/v1/models" >/dev/null 2>&1; then die "port $PORT is in use"; fi
mkdir -p "$REPO/logs"
if [ -f "$REPO/.env" ]; then set -a; source "$REPO/.env"; set +a; fi
# vLLM needs Python.h, which the system Python lacks: use the headers of uv's Python 3.12
HEADER="$(find "$(uv python dir)" -path "*/include/python3.12/Python.h" 2>/dev/null | head -1)"
[ -n "$HEADER" ] || die "Python.h not found; run: uv python install 3.12"
export CPATH="$(dirname "$HEADER")${CPATH:+:$CPATH}"

CUDA_VISIBLE_DEVICES="${GPU:-0}" "$PYTHON" -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" --port "$PORT" --host 127.0.0.1 --trust-remote-code --dtype float16 --enforce-eager \
    --gpu-memory-utilization 0.85 --max-model-len 8192 --seed 0 > "$REPO/logs/vllm_misread.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true; wait 2>/dev/null || true' EXIT
for ((s = 0; ; s += 5)); do
    curl -s --max-time 5 "http://localhost:$PORT/v1/models" >/dev/null 2>&1 && break
    kill -0 "$SERVER" 2>/dev/null || die "vLLM stopped during startup; see logs/vllm_misread.log"
    [ "$s" -lt 900 ] || die "vLLM not ready after 900s"
    sleep 5
done
CUDA_VISIBLE_DEVICES="" "$PYTHON" "$REPO/analysis/evolution_misread.py" --cache "$CACHE" --model "$MODEL" \
    --port "$PORT" --output "$REPO/results/evolution_misread/qwen2.5-1.5b.json"
