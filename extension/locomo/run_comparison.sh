#!/usr/bin/env bash
# =============================================================================
# run_comparison.sh: the Table 1 task with Llama-3.2-1B, once per retrieval version.
#
# "original" runs first and builds the memories; the other versions answer from the same memories.
# Settings of each version: experiments/configs/graph_retrieval.yaml.
#
# Usage, from anywhere:  extension/locomo/run_comparison.sh
#   VERSIONS="graph_speaker graph_speaker_check original_speaker_check" extension/locomo/run_comparison.sh   # prompt test
#   VERSIONS="original_dates graph_dates" CONVS="0 1 2 3 4" JOBS=10 extension/locomo/run_comparison.sh              # date test
#   VERSIONS="graph_tuned" extension/locomo/run_comparison.sh     # only some versions (memories must exist)
# Resumable: finished conversations are kept in results/extension/raw/ and skipped.
# =============================================================================
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
MODEL="${MODEL:-meta-llama/Llama-3.2-1B-Instruct}"
TAG="${TAG:-llama3.2-1b}"
VERSIONS="${VERSIONS:-original graph_tuned graph_tuned_k20 original_cut graph_spec}"
CONVS="${CONVS:-0 1 2 3 4 5 6 7 8 9}"
JOBS="${JOBS:-5}"                    # 5 conversations use about 32 GB of memory
PORT="${PORT:-30000}"
LOGS="$REPO/logs/extension"
WORK="$REPO/a_mem/cached_memories_extension_$TAG"

source extension/serve.sh
die() { log "ERROR: $*"; exit 1; }
prepare_server || exit 1
mkdir -p "$LOGS"

SERVER=""
declare -A job=()   # running conversations: pid -> "version conversation"
cleanup() {
    trap - EXIT INT TERM
    for pid in "${!job[@]}" $SERVER; do kill "$pid" 2>/dev/null || true; done
    wait 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM

start_server "$MODEL" "logs/extension/vllm_$TAG.log" || exit 1

failed=""
finish_one() {
    local pid="" rc=0
    wait -n -p pid "${!job[@]}" || rc=$?
    if [ "$rc" = "0" ]; then log "finished: ${job[$pid]}"
    else log "FAILED: ${job[$pid]}"; failed+=" [${job[$pid]}]"; fi
    unset "job[$pid]"
}
finish_all() {
    while [ "${#job[@]}" -gt 0 ]; do finish_one; done
    [ -z "$failed" ] || die "failed:$failed; see logs/extension/, then rerun to resume"
}
for v in $VERSIONS; do
    out="$REPO/results/extension/raw/${TAG}_$v"
    mkdir -p "$out"
    for c in $CONVS; do
        if [ -f "$out/conv_$c.json" ]; then log "already done: $v conversation $c"; continue; fi
        while [ "${#job[@]}" -ge "$JOBS" ]; do finish_one; done
        log "started: $v conversation $c"
        CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false \
            .venv/bin/python -m extension.locomo.run_eval --version "$v" --model "$MODEL" --conv "$c" --port "$PORT" \
            --work_dir "$WORK" --output "$out/conv_$c.json" > "$LOGS/${TAG}_${v}_conv_$c.log" 2>&1 &
        job[$!]="$v conversation $c"
    done
    # the other versions need the memories that "original" builds; among themselves they can overlap
    if [ "$v" = "original" ]; then finish_all; fi
done
finish_all
log "Done"
