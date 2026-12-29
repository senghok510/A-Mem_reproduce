#!/usr/bin/env bash
# =============================================================================
# run_all.sh: all LoCoMo runs of the extension, on three models, one after the other. Existing memories are reused.
#
#   main      every version of Table 1, then Tables 1, 5, 6 and the evidence found
#   ablation  the tuned graph with one part removed, then the ablation table
#   round2    second round of answers, for run-to-run variation
#
# Usage: extension/locomo/run_all.sh [main] [ablation] [round2]      # default: main ablation
#   MODELS="llama3.2-1b" extension/locomo/run_all.sh main            # one model only
# Resumable: finished conversations are skipped. A step that fails is tried once more, then the queue goes on.
# =============================================================================
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
PY=.venv/bin/python
declare -A MODEL=([llama3.2-1b]=meta-llama/Llama-3.2-1B-Instruct [llama3.2-3b]=meta-llama/Llama-3.2-3B-Instruct
                  [qwen2.5-1.5b]=Qwen/Qwen2.5-1.5B-Instruct)
# finished memories to copy; without them, the version "original" builds its own
declare -A SOURCE=([llama3.2-3b]=a_mem/cached_memories_table1_llama3.2-3b
                   [qwen2.5-1.5b]=a_mem/cached_memories_ablation_qwen2.5-1.5b_full_run2)
read -ra tags <<< "${MODELS:-llama3.2-1b llama3.2-3b qwen2.5-1.5b}"
[ $# -gt 0 ] || set -- main ablation
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }
for t in "${tags[@]}"; do [ -n "${MODEL[$t]:-}" ] || { log "ERROR: unknown model $t"; exit 1; }; done
for s in "$@"; do case "$s" in main|ablation|round2) ;; *) log "ERROR: unknown step $s"; exit 1 ;; esac; done

missing() {   # tag, versions: how many result files are still missing
    local n=0 v c
    for v in $2; do for c in 0 1 2 3 4 5 6 7 8 9; do [ -f "results/extension/raw/$1_$v/conv_$c.json" ] || n=$((n + 1)); done; done
    echo "$n"
}
copy_memories() {   # model, from, to
    local sub="cached_memories_robust_vllm_$1"
    [ -d "$3/$sub" ] && return
    [ "$(ls "$2/$sub"/memory_cache_sample_?.pkl 2>/dev/null | wc -l)" = 10 ] || { log "no complete memories in $2"; return 1; }
    mkdir -p "$3/$sub" && cp -a "$2/$sub/." "$3/$sub/"
}
run() {       # tag, model, versions
    local try
    for try in 1 2; do
        [ "$(missing "$1" "$3")" = 0 ] && break
        log "$1: $3, $(missing "$1" "$3") conversations to do (try $try)"
        MODEL="$2" TAG="$1" VERSIONS="$3" extension/locomo/run_comparison.sh < /dev/null
        sleep 20
    done
    log "$1: $3, $(missing "$1" "$3") conversations missing"
}

export OMP_NUM_THREADS=2
for step in "$@"; do
    for t in "${tags[@]}"; do
        m="${MODEL[$t]}"; memories="a_mem/cached_memories_extension_$t"
        case "$step" in
        main)
            [ -z "${SOURCE[$t]:-}" ] || copy_memories "$m" "${SOURCE[$t]}" "$memories"
            run "$t" "$m" "original graph_tuned graph_tuned_k20 original_cut graph_spec"
            $PY -m extension.locomo.compare "$t"
            $PY -m extension.locomo.compare_metrics "$t"
            CUDA_VISIBLE_DEVICES="" $PY -m extension.locomo.retrieval_accuracy "$memories/cached_memories_robust_vllm_$m" \
                "results/extension/tables/retrieval_accuracy_${t}_memories.csv" ;;
        ablation)
            [ -d "$memories" ] || { log "SKIPPED $t: no memories, run main first"; continue; }
            run "$t" "$m" "no_graph no_bm25 no_question"
            $PY -m extension.locomo.compare "$t" ablation ;;
        round2)
            copy_memories "$m" "$memories" "${memories}_run2" || { log "SKIPPED $t: run main first"; continue; }
            run "${t}_run2" "$m" "original graph_tuned graph_tuned_k20 no_graph" ;;
        esac
    done
done
log "Done: $*"
