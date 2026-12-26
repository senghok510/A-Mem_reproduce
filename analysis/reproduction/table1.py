"""Table 1 (A-Mem rows): our F1 / BLEU-1 next to the paper's, using the paper's k per category.

Reads results/reproduction/raw/amem_<model>_k<k>.json, picks each category from the run with the
k that Table 8 of the paper uses, prints the comparison, and writes
results/reproduction/tables/table1_amem.csv. Models whose result files are missing are skipped,
unless the missing score is in SAVED below; those cells are marked * and explained in the CSV's
note column.

Category 5 (Advers) follows the paper's protocol: answers are scored against the
adversarial answer, which is what upstream's `--legacy_c5_reference` flag does. Runs made
without that flag are rescored from their stored predictions with upstream's own metric
code; the flag changes only the reference string, not the prompt or the prediction, so this
gives the same numbers as re-running with it.

Usage:
    python analysis/reproduction/table1.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "results" / "reproduction" / "raw"
OUT = ROOT / "results" / "reproduction" / "tables" / "table1_amem.csv"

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


ADVERS = 5  # LoCoMo category id

# Scores whose raw predictions were lost: (model, category id) -> (F1, BLEU-1). Used only while the
# result file is missing. Source: plots/reproduction/table1_plotted.csv at commit 301c881.
SAVED = {("qwen2.5-3b", 3): (9.28, 8.87)}


def advers_paper_protocol(result: dict) -> tuple[float, float]:
    """Category-5 (F1, BLEU-1), x100, scored against the adversarial answer as in the paper."""
    if result.get("legacy_c5_reference"):
        m = result["aggregate_metrics"][f"category_{ADVERS}"]
        return m["f1"]["mean"] * 100, m["bleu1"]["mean"] * 100
    sys.path.insert(0, str(ROOT / "a_mem"))
    from utils import calculate_bleu_scores, simple_tokenize  # upstream's own metric code

    f1s, bleus = [], []
    for r in result["individual_results"]:
        if r["category"] != ADVERS:
            continue
        pred = str(r.get("prediction") or "").strip()
        ref = str(r.get("adversarial_answer") or "").strip()
        if not pred or not ref:  # upstream's calculate_metrics returns all zeros here
            f1s.append(0.0)
            bleus.append(0.0)
            continue
        p, g = set(simple_tokenize(pred)), set(simple_tokenize(ref))
        common = p & g
        if not p or not g or not common:
            f1s.append(0.0)
        else:
            prec, rec = len(common) / len(p), len(common) / len(g)
            f1s.append(2 * prec * rec / (prec + rec))
        bleus.append(calculate_bleu_scores(pred, ref)["bleu1"])
    return 100 * sum(f1s) / len(f1s), 100 * sum(bleus) / len(bleus)


def uses_saved(model: str, cat: int) -> bool:
    """True if this cell has to come from SAVED because its result file is missing."""
    path = RAW / f"amem_{model}_k{PAPER_K[model][cat - 1]}.json"
    return (model, cat) in SAVED and not path.exists()


def ours(model: str, allow_saved: bool = False) -> list[tuple[float, float]] | None:
    """Our (F1, BLEU-1) per category, x100, or None if a needed run is missing.

    With allow_saved, a missing run is filled from SAVED where possible.
    """
    row = []
    for cat, k in enumerate(PAPER_K[model], start=1):
        path = RAW / f"amem_{model}_k{k}.json"
        if allow_saved and uses_saved(model, cat):
            row.append(SAVED[model, cat])
            continue
        if not path.exists():
            return None
        result = json.loads(path.read_text())
        if cat == ADVERS:
            row.append(advers_paper_protocol(result))
            continue
        m = result["aggregate_metrics"][f"category_{cat}"]
        row.append((m["f1"]["mean"] * 100, m["bleu1"]["mean"] * 100))
    return row


def main() -> None:
    rows, notes = [], []
    print(f"{'model':<14}{'source':<8}" + "".join(f"{c:>18}" for c in CATEGORIES))
    print(f"{'':<22}" + "".join(f"{'F1':>9}{'BLEU-1':>9}" for _ in CATEGORIES))
    for model in PAPER:
        mine = ours(model, allow_saved=True)
        if mine is None:
            continue
        saved = [c for c in range(1, len(CATEGORIES) + 1) if uses_saved(model, c)]
        note = "; ".join(f"{CATEGORIES[c - 1]}: saved score, k={PAPER_K[model][c - 1]} predictions lost" for c in saved)
        if note:
            notes.append(f"* {model} {note}")
        for source, vals in (("ours", mine), ("paper", PAPER[model])):
            marks = ["*" if source == "ours" and c in saved else "" for c in range(1, len(vals) + 1)]
            print(f"{model:<14}{source:<8}"
                  + "".join(f"{f'{f:.2f}{s}':>9}{f'{b:.2f}{s}':>9}" for (f, b), s in zip(vals, marks)))
            rows.append([model, source] + [round(x, 2) for pair in vals for x in pair]
                        + [note if source == "ours" else ""])
        diff = [(a - p, b - q) for (a, b), (p, q) in zip(mine, PAPER[model])]
        print(f"{'':<14}{'diff':<8}" + "".join(f"{f:>+9.2f}{b:>+9.2f}" for f, b in diff))
        print()

    if not rows:
        print("No complete model yet: each model needs a run for every k it uses in Table 8.")
        return
    for line in notes:
        print(line)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "source"] + [f"{c}_{m}" for c in CATEGORIES for m in ("f1", "bleu1")] + ["note"])
        w.writerows(rows)
    print(f"Wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
