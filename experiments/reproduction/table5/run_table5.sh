#!/usr/bin/env bash
# =============================================================================
# run_table5.sh: Table 5 (ROUGE-2 / ROUGE-L, A-Mem rows) from finished runs.
#
# Table 5 scores the same predictions as Table 1 with different metrics, so this
# needs no GPU, vLLM server or API key.
#
#   1. Restore any missing k=10 result file from git history (commit 4dbfb08).
#      Files already in results/reproduction/raw/ are never overwritten.
#   2. Print ours vs paper and write results/reproduction/tables/table5_amem.csv.
#
# qwen2.5-3b OpenDom needs amem_qwen2.5-3b_k50.json, from table1/run_qwen3b_opendom.sh. Without it,
# that cell shows n/a.
#
# Usage (from anywhere):
#   experiments/reproduction/table5/run_table5.sh
# =============================================================================
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PYTHON="${PYTHON:-$REPO/.venv/bin/python}"
RAW="$REPO/results/reproduction/raw"
RESULTS_COMMIT="${RESULTS_COMMIT:-4dbfb08}"   # last commit that tracked the raw results

[ -x "$PYTHON" ] || { echo "ERROR: Python not found: $PYTHON" >&2; exit 1; }
mkdir -p "$RAW"

for name in amem_qwen2.5-1.5b_k10 amem_qwen2.5-3b_k10 amem_llama3.2-1b_k10; do
    out="$RAW/$name.json"
    if [ -f "$out" ]; then
        echo "== found $name.json"
        continue
    fi
    # Write to a temp name first, so a failed restore never leaves a partial result file.
    if git -C "$REPO" show "$RESULTS_COMMIT:results/raw/$name.json" > "$out.tmp"; then
        mv "$out.tmp" "$out"
        echo "== restored $name.json from $RESULTS_COMMIT"
    else
        rm -f "$out.tmp"
        echo "ERROR: cannot restore $name.json from $RESULTS_COMMIT (shallow clone?)" >&2
        exit 1
    fi
done

echo
"$PYTHON" "$REPO/analysis/reproduction/table5.py"
