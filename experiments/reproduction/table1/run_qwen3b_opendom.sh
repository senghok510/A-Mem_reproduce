#!/usr/bin/env bash
# =============================================================================
# run_qwen3b_opendom.sh: the missing Qwen2.5-3B OpenDom score (k=50 in the paper's Table 8).
#
# The first k=50 predictions and the memories were lost. This rebuilds the memories (hours), then
# answers only the 96 OpenDom questions, the only category that uses k=50 for this model. The other
# categories come from amem_qwen2.5-3b_k10.json.
#
# Writes results/reproduction/raw/amem_qwen2.5-3b_k50.json. It holds OpenDom only.
# Usage, from anywhere:  experiments/reproduction/table1/run_qwen3b_opendom.sh    (resumable)
# =============================================================================
set -euo pipefail
export MODEL="Qwen/Qwen2.5-3B-Instruct" TAG="qwen2.5-3b" KS="50" CATEGORIES="3"
exec "$(dirname "${BASH_SOURCE[0]}")/run_llama3b_parallel.sh"
