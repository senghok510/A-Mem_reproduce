#!/usr/bin/env bash
# =============================================================================
# run.sh: Adaptive-k retrieval on LoCoMo. Compares three searches on the same memories:
#   fixed_k                the original A-Mem search, k=10
#   adaptive_k_no_buffer   cut at the largest similarity gap
#   adaptive_k_b5_top90    the same, ignoring the lowest 10% and adding 5 notes
#
# Usage, from anywhere:  extension/adaptive_k/run.sh              # Qwen2.5-1.5B, then Llama-3.2-1B
#   MODELS="qwen2.5-1.5b" extension/adaptive_k/run.sh             # one model
#   RATIO=0.1 extension/adaptive_k/run.sh                         # quick test: first conversation only
# Memories: those of extension/locomo/run_all.sh if all 10 exist, otherwise it builds its own (hours).
# Resumable: memories and answers are saved as it goes, and finished ones are skipped.
# Writes results/extension/adaptive_k/<model>_r<ratio>/ and cross_model_*.csv next to it.
# =============================================================================
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$REPO"
PY=.venv/bin/python
declare -A MODEL=([qwen2.5-1.5b]=Qwen/Qwen2.5-1.5B-Instruct [llama3.2-1b]=meta-llama/Llama-3.2-1B-Instruct)
MODELS="${MODELS:-qwen2.5-1.5b llama3.2-1b}"
RATIO="${RATIO:-1.0}"
PORT="${PORT:-30000}"
OUT="${OUT:-results/extension/adaptive_k}"
MAX_LEN="${MAX_LEN:-8192}"; GPU_MEM="${GPU_MEM:-0.75}"     # settings of the reported run; longer prompts are cut to fit
LOGS="logs/adaptive_k"
for t in $MODELS; do [ -n "${MODEL[$t]:-}" ] || { echo "ERROR: unknown model $t (use: ${!MODEL[*]})"; exit 1; }; done
mkdir -p "$LOGS" "$OUT"
source extension/serve.sh
prepare_server || exit 1

SERVER=""
stop() { if [ -n "$SERVER" ]; then kill "$SERVER" 2>/dev/null || true; wait "$SERVER" 2>/dev/null || true; SERVER=""; fi; }
trap stop EXIT; trap 'exit 130' INT TERM

for t in $MODELS; do
    m="${MODEL[$t]}"
    cache="a_mem/cached_memories_extension_$t/cached_memories_robust_vllm_$m"
    [ "$(ls "$cache"/memory_cache_sample_?.pkl 2>/dev/null | wc -l)" = 10 ] || cache="a_mem/cached_memories_adaptive_k_$t"
    start_server "$m" "$LOGS/vllm_$t.log" || exit 1
    log "$t: memories in $cache (progress: $LOGS/$t.log)"
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 \
        $PY -m extension.adaptive_k.adaptive_k --model "$m" --ratio "$RATIO" --sglang_port "$PORT" \
        --cache_dir "$cache" --output_dir "$OUT/${t}_r$RATIO" > "$LOGS/$t.log" 2>&1 \
        || { log "ERROR: $t failed; see $LOGS/$t.log, then rerun to resume"; exit 1; }
    stop; sleep 20                                         # let the GPU release its memory
done
$PY -m extension.adaptive_k.compare_models --results "$OUT" --ratio "$RATIO"
log "Done"
