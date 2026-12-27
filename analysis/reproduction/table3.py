"""Ablation (paper Table 3): A-Mem with parts removed, next to full A-Mem, on qwen2.5-1.5b by default.

The paper ran this on gpt-4o-mini, so this tests the same claim on another model; the paper's rows are
printed for direction, not as a target.

Results come in rounds. Round 1 is the Table 1 run (full A-Mem) and the first run without LG & ME. Later
rounds come from experiments/reproduction/table3/run_ablation.sh. Versions are compared within a round, and
the same version across rounds shows how much scores change between runs. A run that does not cover
all 10 conversations is left out.

Reads  results/reproduction/raw/amem_<model>_k10.json
       results/reproduction/raw/ablation/<model>_<variant>_k10[_run<N>]/conv_*.json
Writes results/reproduction/tables/table3_ablation.csv (other models: table3_ablation_<model>.csv)

The 95% margins cover the choice of questions only. Advers is scored against the trap answer, as in the
paper, so a lower score there means the model was misled LESS often.

Usage:
    python analysis/reproduction/table3.py [model]
"""

from __future__ import annotations

import csv
import json
import re
import statistics as st
import sys

from table1 import ADVERS, CATEGORIES, RAW, ROOT, advers_paper_protocol

DEFAULT = "qwen2.5-1.5b"
MODEL = sys.argv[1] if len(sys.argv) > 1 else DEFAULT
OUT = ROOT / "results" / "reproduction" / "tables" / (
    "table3_ablation.csv" if MODEL == DEFAULT else f"table3_ablation_{MODEL}.csv")
N_CONVS = 10
LABELS = {"no_lg_me": "w/o LG & ME", "no_me": "w/o ME", "full": "A-Mem"}

# Table 3 (gpt-4o-mini): (F1, BLEU-1) per category
PAPER = {
    "no_lg_me": [(9.65, 7.09), (24.55, 19.48), (7.77, 6.70), (13.28, 10.30), (15.32, 18.02)],
    "no_me": [(21.35, 15.13), (31.24, 27.31), (10.13, 10.85), (39.17, 34.70), (44.16, 45.33)],
    "full": [(27.02, 20.09), (45.85, 36.67), (12.14, 12.00), (44.65, 37.06), (50.03, 49.47)],
}


def by_category(results: list[dict]) -> list[list[tuple[str, float, float]]]:
    """Per category, (question, F1, BLEU-1) x100 for every question, in dataset order."""
    out = [[] for _ in CATEGORIES]
    for r in results:
        if r["category"] == ADVERS:
            f1, bleu = advers_paper_protocol({"individual_results": [r]})
        else:
            f1, bleu = 100 * r["metrics"]["f1"], 100 * r["metrics"]["bleu1"]
        out[r["category"] - 1].append((r["question"], f1, bleu))
    return out


def load_runs() -> dict[tuple[str, int], list]:
    """{(variant, round): questions by category} for every complete run."""
    full = json.loads((RAW / f"amem_{MODEL}_k10.json").read_text())["individual_results"]
    runs = {("full", 1): by_category(full)}
    for folder in sorted((RAW / "ablation").glob(f"{MODEL}_*_k10*")):
        m = re.fullmatch(rf"{re.escape(MODEL)}_(\w+?)_k10(?:_run(\d+))?", folder.name)
        files = {int(p.stem.split("_")[1]): p for p in folder.glob("conv_*.json")}
        if not m or not files:
            continue
        variant, rnd = m[1], int(m[2] or 1)
        if len(files) < N_CONVS:
            print(f"Left out, incomplete: {LABELS[variant]} round {rnd}, conversations {sorted(files)}")
            continue
        parts = [json.loads(files[c].read_text()) for c in sorted(files)]
        if failed := sum(p["llm_failures"].get("answer", 0) for p in parts):
            print(f"WARNING: {LABELS[variant]} round {rnd}: {failed} answers failed and were scored 0")
        runs[variant, rnd] = by_category([q for p in parts for q in p["individual_results"]])
    return runs


def change(a: list, b: list) -> str:
    """a minus b in F1 points per category, over the same questions, with a 95% margin."""
    cells = []
    for x, y in zip(a, b):
        if [q[0] for q in x] != [q[0] for q in y]:
            sys.exit("ERROR: two runs do not cover the same questions")
        d = [p[1] - q[1] for p, q in zip(x, y)]
        cells.append(f"{st.mean(d):+.1f} ±{1.96 * st.stdev(d) / len(d) ** 0.5:.1f}")
    return "".join(f"{c:>18}" for c in cells)


def main() -> None:
    runs = load_runs()
    order = sorted(runs, key=lambda r: (r[1], list(LABELS).index(r[0])))
    print(f"\n{'':<30}" + "".join(f"{c:>18}" for c in CATEGORIES))
    print(f"{'':<30}" + "".join(f"{'F1':>9}{'BLEU-1':>9}" for _ in CATEGORIES))
    rows = []

    def add(source: str, label: str, rnd, pairs: list) -> None:
        name = f"{label}, round {rnd}" if rnd else label
        print(f"  {name:<28}" + "".join(f"{f:>9.2f}{b:>9.2f}" for f, b in pairs))
        rows.append([source, label, rnd] + [round(x, 2) for pair in pairs for x in pair])

    print(MODEL)
    for v, rnd in order:
        add(MODEL, LABELS[v], rnd, [(st.mean(q[1] for q in c), st.mean(q[2] for q in c)) for c in runs[v, rnd]])
    print("gpt-4o-mini (paper)")
    for v, label in LABELS.items():
        add("gpt-4o-mini (paper)", label, "", PAPER[v])

    print("\nF1 change from full A-Mem in the same round, with 95% margin")
    for v, rnd in order:
        if v != "full" and ("full", rnd) in runs:
            print(f"  {f'{LABELS[v]}, round {rnd}':<28}" + change(runs[v, rnd], runs["full", rnd]))
    print("\nF1 change between rounds of the same version (run-to-run variation)")
    for v, rnd in order:
        if (v, 1) in runs and rnd > 1:
            print(f"  {f'{LABELS[v]}, round {rnd} vs 1':<28}" + change(runs[v, rnd], runs[v, 1]))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "variant", "round"] + [f"{c}_{m}" for c in CATEGORIES for m in ("f1", "bleu1")])
        w.writerows(rows)
    print(f"\nWrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
