"""Table 6 (A-Mem rows): our METEOR / SBERT similarity next to the paper's, using the paper's k per category.

Same predictions as Tables 1 and 5, scored with different metrics, so no LLM is run here. Reads
results/reproduction/raw/amem_<model>_k<k>.json and writes
results/reproduction/tables/table6_amem.csv.

As in table5.py, categories whose run is missing are shown as n/a (empty in the CSV), never
filled in from another k, and models with no result files at all are skipped.

Category 5 (Advers) follows the paper's protocol, as in table1.py: runs made without
`--legacy_c5_reference` are rescored against the adversarial answer from their stored
predictions, with upstream's own metric code.

Usage:
    python analysis/reproduction/table6.py
"""

from __future__ import annotations

import csv
import json
import sys

from table1 import ADVERS, CATEGORIES, PAPER_K, RAW, ROOT
from table5 import show

OUT = ROOT / "results" / "reproduction" / "tables" / "table6_amem.csv"

# Table 6, A-Mem rows: (METEOR, SBERT) per category
PAPER = {
    "gpt-4o-mini": [(16.36, 49.46), (23.43, 70.49), (8.36, 38.48), (42.32, 59.38), (45.64, 53.26)],
    "gpt-4o": [(17.53, 55.96), (13.10, 45.40), (10.62, 38.87), (41.93, 62.47), (32.34, 40.11)],
    "qwen2.5-1.5b": [(9.49, 43.49), (11.92, 61.65), (9.11, 42.58), (19.69, 41.93), (40.64, 52.44)],
    "qwen2.5-3b": [(6.25, 33.72), (14.04, 62.54), (6.56, 30.60), (15.98, 33.98), (27.36, 33.72)],
    "llama3.2-1b": [(9.01, 45.16), (7.50, 54.79), (8.30, 43.42), (22.46, 47.07), (53.72, 68.00)],
    "llama3.2-3b": [(9.74, 39.32), (13.19, 59.70), (8.09, 32.27), (24.30, 42.86), (39.74, 46.76)],
}

Pair = tuple[float, float]


def advers_paper_protocol(result: dict) -> Pair:
    """Category-5 (METEOR, SBERT), x100, scored against the adversarial answer."""
    sys.path.insert(0, str(ROOT / "a_mem"))
    from utils import calculate_meteor_score, calculate_sentence_similarity  # upstream's own metric code

    # Upstream returns 0 instead of failing when WordNet or the SBERT model is unavailable.
    probe = "a short test sentence"
    if calculate_meteor_score(probe, probe) < 0.9 or calculate_sentence_similarity(probe, probe) < 0.9:
        sys.exit("ERROR: METEOR (NLTK wordnet) or SBERT (all-MiniLM-L6-v2) is not available; scores would be 0")

    meteor, sbert = [], []
    for r in result["individual_results"]:
        if r["category"] != ADVERS:
            continue
        pred = str(r.get("prediction") or "").strip()
        ref = str(r.get("adversarial_answer") or "").strip()
        # upstream's calculate_metrics returns all zeros for an empty side
        meteor.append(calculate_meteor_score(pred, ref) if pred and ref else 0.0)
        sbert.append(calculate_sentence_similarity(pred, ref) if pred and ref else 0.0)
    return 100 * sum(meteor) / len(meteor), 100 * sum(sbert) / len(sbert)


def ours(model: str) -> list[Pair | None]:
    """Our (METEOR, SBERT) per category, x100; None where the needed run is missing."""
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
            row.append((m["meteor"]["mean"] * 100, m["sbert_similarity"]["mean"] * 100))
    return row


def main() -> None:
    table = {m: row for m in PAPER if any(row := ours(m))}
    if not table:
        sys.exit(f"No result files found in {RAW.relative_to(ROOT)}/")

    print(f"{'model':<14}{'source':<8}" + "".join(f"{c:>18}" for c in CATEGORIES))
    print(f"{'':<22}" + "".join(f"{'METEOR':>9}{'SBERT':>9}" for _ in CATEGORIES))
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
        w.writerow(["model", "source"] + [f"{c}_{m}" for c in CATEGORIES for m in ("meteor", "sbert")])
        w.writerows(rows)
    print(f"Wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
