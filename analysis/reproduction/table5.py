"""Table 5 (A-Mem rows): our ROUGE-2 / ROUGE-L next to the paper's, using the paper's k per category.

Same predictions as Table 1, scored with different metrics, so no model is run here. Reads
results/reproduction/raw/amem_<model>_k<k>.json and writes
results/reproduction/tables/table5_amem.csv.

Unlike table1.py, a model with only some of its k values is still printed: categories whose
run is missing are shown as n/a (empty in the CSV), never filled in from another k. Models
with no result files at all are skipped.

Category 5 (Advers) follows the paper's protocol, as in table1.py: runs made without
`--legacy_c5_reference` are rescored against the adversarial answer from their stored
predictions, with upstream's own ROUGE code.

Usage:
    python analysis/reproduction/table5.py
"""

from __future__ import annotations

import csv
import json
import sys

from table1 import ADVERS, CATEGORIES, PAPER_K, RAW, ROOT

OUT = ROOT / "results" / "reproduction" / "tables" / "table5_amem.csv"

# Table 5, A-Mem rows: (ROUGE-2, ROUGE-L) per category
PAPER = {
    "gpt-4o-mini": [(10.61, 25.86), (21.39, 44.27), (3.42, 12.09), (29.50, 45.18), (42.62, 50.04)],
    "gpt-4o": [(12.76, 31.71), (9.82, 25.04), (6.09, 16.63), (33.67, 50.31), (30.31, 36.34)],
    "qwen2.5-1.5b": [(4.88, 17.94), (5.88, 27.23), (3.44, 16.87), (12.32, 24.38), (36.32, 46.60)],
    "qwen2.5-3b": [(2.91, 12.42), (8.11, 27.74), (1.51, 7.51), (8.80, 17.57), (21.39, 27.98)],
    "llama3.2-1b": [(4.82, 19.31), (1.84, 20.47), (5.99, 18.49), (14.82, 29.78), (46.76, 60.23)],
    "llama3.2-3b": [(6.02, 17.62), (7.93, 27.97), (5.38, 13.00), (16.89, 28.55), (35.48, 42.25)],
}

Pair = tuple[float, float]


def advers_paper_protocol(result: dict) -> Pair:
    """Category-5 (ROUGE-2, ROUGE-L), x100, scored against the adversarial answer."""
    sys.path.insert(0, str(ROOT / "a_mem"))
    from utils import calculate_rouge_scores  # upstream's own metric code

    r2, rl = [], []
    for r in result["individual_results"]:
        if r["category"] != ADVERS:
            continue
        pred = str(r.get("prediction") or "").strip()
        ref = str(r.get("adversarial_answer") or "").strip()
        # upstream's calculate_metrics returns all zeros for an empty side
        s = calculate_rouge_scores(pred, ref) if pred and ref else {"rouge2_f": 0.0, "rougeL_f": 0.0}
        r2.append(s["rouge2_f"])
        rl.append(s["rougeL_f"])
    return 100 * sum(r2) / len(r2), 100 * sum(rl) / len(rl)


def ours(model: str) -> list[Pair | None]:
    """Our (ROUGE-2, ROUGE-L) per category, x100; None where the needed run is missing."""
    runs = {}
    for k in set(PAPER_K[model]):
        path = RAW / f"amem_{model}_k{k}.json"
        if path.exists():
            runs[k] = json.loads(path.read_text())
    row = []
    for cat, k in enumerate(PAPER_K[model], start=1):
        if k not in runs:
            row.append(None)
        elif cat == ADVERS and not runs[k].get("legacy_c5_reference"):
            row.append(advers_paper_protocol(runs[k]))
        else:
            m = runs[k]["aggregate_metrics"][f"category_{cat}"]
            row.append((m["rouge2_f"]["mean"] * 100, m["rougeL_f"]["mean"] * 100))
    return row


def show(model: str, source: str, pairs: list[Pair | None], fmt: str = ">9.2f") -> None:
    cells = (f"{p[0]:{fmt}}{p[1]:{fmt}}" if p else f"{'n/a':>9}{'n/a':>9}" for p in pairs)
    print(f"{model:<14}{source:<8}" + "".join(cells))


def main() -> None:
    table = {m: row for m in PAPER if any(row := ours(m))}
    if not table:
        sys.exit(f"No result files found in {RAW.relative_to(ROOT)}/")

    print(f"{'model':<14}{'source':<8}" + "".join(f"{c:>18}" for c in CATEGORIES))
    print(f"{'':<22}" + "".join(f"{'RGE-2':>9}{'RGE-L':>9}" for _ in CATEGORIES))
    rows, missing = [], []
    for model, mine in table.items():
        paper = PAPER[model]
        show(model, "ours", mine)
        show(model, "paper", paper)
        show("", "diff", [(a[0] - p[0], a[1] - p[1]) if a else None for a, p in zip(mine, paper)], ">+9.2f")
        print()
        for source, pairs in (("ours", mine), ("paper", paper)):
            rows.append([model, source] + [round(x, 2) if x is not None else ""
                                           for p in pairs for x in (p or (None, None))])
        missing += [f"{model} {c}: needs amem_{model}_k{k}.json"
                    for c, k, p in zip(CATEGORIES, PAPER_K[model], mine) if p is None]

    for line in missing:
        print(f"n/a  {line}")
    skipped = [m for m in PAPER if m not in table]
    if skipped:
        print("Skipped, no result files:", ", ".join(skipped))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "source"] + [f"{c}_{m}" for c in CATEGORIES for m in ("rouge2", "rougeL")])
        w.writerows(rows)
    print(f"Wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
