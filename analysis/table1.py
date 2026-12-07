"""Table 1 (A-Mem rows): our F1 / BLEU-1 next to the paper's, using the paper's k per category.

Reads results/raw/amem_<model>_k<k>.json, picks each category from the run with the
k that Table 8 of the paper uses, prints the comparison, and writes
results/tables/table1_amem.csv. Models whose result files are missing are skipped.

Usage:
    python analysis/table1.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw"
OUT = ROOT / "results" / "tables" / "table1_amem.csv"

CATEGORIES = ["MultiHop", "Temporal", "OpenDom", "SingleHop", "Advers"]  # LoCoMo categories 1..5

# Table 8: k used for each category (MultiHop, Temporal, OpenDom, SingleHop, Advers)
PAPER_K = {
    "gpt-4o-mini": [40, 40, 50, 50, 40],
    "gpt-4o": [40, 40, 50, 50, 40],
    "qwen2.5-1.5b": [10, 10, 10, 10, 10],
    "qwen2.5-3b": [10, 10, 50, 10, 10],
    "llama3.2-1b": [10, 10, 10, 10, 10],
    "llama3.2-3b": [10, 20, 10, 10, 10],
}

# Table 1, A-Mem rows: (F1, BLEU-1) per category
PAPER = {
    "gpt-4o-mini": [(27.02, 20.09), (45.85, 36.67), (12.14, 12.00), (44.65, 37.06), (50.03, 49.47)],
    "gpt-4o": [(32.86, 23.76), (39.41, 31.23), (17.10, 15.84), (48.43, 42.97), (36.35, 35.53)],
    "qwen2.5-1.5b": [(18.23, 11.94), (24.32, 19.74), (16.48, 14.31), (23.63, 19.23), (46.00, 43.26)],
    "qwen2.5-3b": [(12.57, 9.01), (27.59, 25.07), (7.12, 7.28), (17.23, 13.12), (27.91, 25.15)],
    "llama3.2-1b": [(19.06, 11.71), (17.80, 10.28), (17.55, 14.67), (28.51, 24.13), (58.81, 54.28)],
    "llama3.2-3b": [(17.44, 11.74), (26.38, 19.50), (12.53, 11.83), (28.14, 23.87), (42.04, 40.60)],
}


def ours(model: str) -> list[tuple[float, float]] | None:
    """Our (F1, BLEU-1) per category, x100, or None if a needed run is missing."""
    row = []
    for cat, k in enumerate(PAPER_K[model], start=1):
        path = RAW / f"amem_{model}_k{k}.json"
        if not path.exists():
            return None
        m = json.loads(path.read_text())["aggregate_metrics"][f"category_{cat}"]
        row.append((m["f1"]["mean"] * 100, m["bleu1"]["mean"] * 100))
    return row


def main() -> None:
    rows = []
    print(f"{'model':<14}{'source':<8}" + "".join(f"{c:>18}" for c in CATEGORIES))
    print(f"{'':<22}" + "".join(f"{'F1':>9}{'BLEU-1':>9}" for _ in CATEGORIES))
    for model in PAPER:
        mine = ours(model)
        if mine is None:
            continue
        for source, vals in (("ours", mine), ("paper", PAPER[model])):
            print(f"{model:<14}{source:<8}" + "".join(f"{f:>9.2f}{b:>9.2f}" for f, b in vals))
            rows.append([model, source] + [round(x, 2) for pair in vals for x in pair])
        diff = [(a - p, b - q) for (a, b), (p, q) in zip(mine, PAPER[model])]
        print(f"{'':<14}{'diff':<8}" + "".join(f"{f:>+9.2f}{b:>+9.2f}" for f, b in diff))
        print()

    if not rows:
        print("No complete model yet: each model needs a run for every k it uses in Table 8.")
        return
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "source"] + [f"{c}_{m}" for c in CATEGORIES for m in ("f1", "bleu1")])
        w.writerows(rows)
    print(f"Wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
