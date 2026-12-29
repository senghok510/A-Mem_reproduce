"""Scores of the EverMemBench answers: one row per version and question group, each compared with "original".

Written answers: token F1 and BLEU-1 as for LoCoMo (not the benchmark's GPT judge, so not comparable with its paper).
Multiple choice: accuracy. The best constant letter is printed as the level reached without using the memory.
Evidence: "hit" = at least one evidence message shown; "recall" = share of the evidence messages shown.
Changes are paired by question, with a 95% margin (1.96 sd / sqrt(n)) for the choice of questions only.
"score_sd" is the standard deviation between the projects, each scored on its own.
"projects_better" counts the projects (out of 5) in which the version scores higher than the reference.

Usage: python -m extension.evermem.score [llama3.2-3b_n2500]
Reads results/extension/evermem/<run>/, writes results/extension/tables/evermem_<run>.csv
"""

import json
import sys
from collections import Counter

import numpy as np

from extension.common import RESULTS, TABLES, margin95, write_csv
from extension.evermem.data import PROJECTS
from utils import calculate_bleu_scores, simple_tokenize  # noqa: E402

VERSIONS = ["original", "graph_tuned", "no_graph"]


def f1(prediction: str, reference: str) -> float:
    """Token-set F1, as in a_mem/utils.calculate_metrics."""
    p, r = set(simple_tokenize(prediction)), set(simple_tokenize(reference))
    common = len(p & r)
    return 2 * common / (len(p) + len(r)) if common else 0.0


def main() -> None:
    run = sys.argv[1] if len(sys.argv) > 1 else "llama3.2-3b_n2500"
    data = {v: [{**r, "project": p} for p in PROJECTS for r in
                json.loads((RESULTS / f"evermem/{run}/{v}_{p}.json").read_text())["results"]] for v in VERSIONS}
    ids = [(r["project"], r["id"]) for r in data["original"]]
    assert all([(r["project"], r["id"]) for r in rows] == ids for rows in data.values()), "versions have other questions"
    base = data["original"]
    choice = np.array([bool(r["options"]) for r in base])
    kind, project = np.array([r["kind"] for r in base]), np.array([r["project"] for r in base])
    score = {v: 100 * np.array([float(r["correct"]) if r["options"] else f1(r["prediction"], str(r["answer"])) for r in rows])
             for v, rows in data.items()}
    bleu = {v: 100 * np.array([0.0 if r["options"] else calculate_bleu_scores(r["prediction"], str(r["answer"]))["bleu1"]
                               for r in rows]) for v, rows in data.items()}
    column = {v: {c: np.array([float(r[c]) for r in rows]) for c in ("hit", "recall", "tokens")} for v, rows in data.items()}
    groups = [("written (F1)", ~choice), ("multiple choice (accuracy)", choice)]
    groups += [(k, kind == k) for k in dict.fromkeys(kind)] + [("all (evidence only)", np.ones(len(base), bool))]
    out = []
    for name, m in groups:
        for v in VERSIONS:
            row = {"group": name, "version": v, "questions": int(m.sum())}
            if "evidence" not in name:
                row["score"] = round(score[v][m].mean(), 1)
                per_project = [score[v][m & (project == p)].mean() for p in PROJECTS if (m & (project == p)).any()]
                row["score_sd"] = round(np.std(per_project, ddof=1), 1)
                row["bleu1"] = round(bleu[v][m].mean(), 1) if not choice[m].any() else ""
            for c in ("hit", "recall"):
                row[c] = round(100 * column[v][c][m].mean(), 1)
            row["tokens"] = round(column[v]["tokens"][m].mean())
            for ref in ("original", "no_graph"):
                if v == ref or v == "original":
                    continue
                if "evidence" not in name:
                    d = score[v][m] - score[ref][m]
                    row[f"change_vs_{ref}"], row[f"margin_vs_{ref}"] = round(d.mean(), 1), round(margin95(d), 1)
                    row[f"projects_better_{ref}"] = sum(d[project[m] == p].mean() > 0 for p in PROJECTS if (project[m] == p).any())
                d = 100 * (column[v]["recall"][m] - column[ref]["recall"][m])
                row[f"recall_change_vs_{ref}"], row[f"recall_margin_vs_{ref}"] = round(d.mean(), 1), round(margin95(d), 1)
            out.append(row)
    for r in out:
        print("  ".join(f"{k}={v}" for k, v in r.items() if v != ""))
    right = Counter(r["answer"].strip() for r in base if r["options"])
    print("\nCorrect letters:", dict(right), f"-> best constant letter {100 * max(right.values()) / choice.sum():.1f}%")
    for v in VERSIONS:
        print(v, "chosen letters:", dict(Counter(r["prediction"][:1] for r in data[v] if r["options"])))
        print("   per project, written / choice:", " ".join(
            f"{p}: {score[v][(project == p) & ~choice].mean():.1f}/{score[v][(project == p) & choice].mean():.1f}" for p in PROJECTS))
    write_csv(TABLES / f"evermem_{run}.csv", out)


if __name__ == "__main__":
    main()
