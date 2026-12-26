#!/usr/bin/env bash
# Runs A-Mem on the full LoCoMo set for several k values, then prints Table 1.
#
# Usage (from anywhere):
#   experiments/reproduction/table1/run_amem.sh                                   # gpt-4o-mini, k = 10..50
#   MODEL=gpt-4o KS="40 50" experiments/reproduction/table1/run_amem.sh
#   BACKEND=ollama MODEL=qwen2.5:3b KS="10 50" experiments/reproduction/table1/run_amem.sh
#
# A finished result file is skipped, so rerunning resumes where it stopped.
# The first k builds and caches the memories; later k values reuse them.
set -euo pipefail
cd "$(dirname "$0")/../../.."

BACKEND="${BACKEND:-openai}"
MODEL="${MODEL:-gpt-4o-mini}"
KS="${KS:-10 20 30 40 50}"
TAG="${MODEL//:/-}"            # qwen2.5:3b -> qwen2.5-3b

source .venv/bin/activate
if [ -f .env ]; then set -a; source .env; set +a; fi
mkdir -p logs results/reproduction/raw

for k in $KS; do
    out="results/reproduction/raw/amem_${TAG}_k${k}.json"
    if [ -f "$out" ]; then
        echo "== skip k=$k: $out exists"
        continue
    fi
    echo "== $(date '+%H:%M:%S') running $MODEL ($BACKEND) k=$k -> $out"
    (cd a_mem && python test_advanced_robust.py \
        --backend "$BACKEND" --model "$MODEL" \
        --retrieve_k "$k" --seed 42 \
        --output "../$out") 2>&1 | tee "logs/amem_${TAG}_k${k}.log"
done

echo
echo "== k sweep"
python analysis/summarize.py results/reproduction/raw/amem_${TAG}_k*.json
echo
python analysis/reproduction/table1.py
