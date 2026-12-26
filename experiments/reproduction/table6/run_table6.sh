#!/usr/bin/env bash
# =============================================================================
# run_table6.sh: Table 6 (METEOR / SBERT similarity, A-Mem rows) from finished runs.
#
# Table 6 scores the same predictions as Table 1 with different metrics, so this
# needs no vLLM server or API key.
#
#   1. Restore any missing k=10 result file from git history (commit 4dbfb08).
#      Files already in results/reproduction/raw/ are never overwritten.
#   2. Print ours vs paper and write results/reproduction/tables/table6_amem.csv.
#   3. Draw plots/table6/table6_ours_vs_paper.png (without qwen2.5-3b, as for Table 5).
#
# qwen2.5-3b OpenDom shows n/a: the paper uses k=50 there and that file is lost.
# If amem_qwen2.5-3b_k50.json is ever regenerated, rerunning this fills it in.
#
# Usage (from anywhere):
#   experiments/reproduction/table6/run_table6.sh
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
"$PYTHON" "$REPO/analysis/reproduction/table6.py"
"$PYTHON" "$REPO/plots/table6/plot_table6.py"
