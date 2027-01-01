"""95% bootstrap intervals over questions for our Table 1 scores (F1 and BLEU-1), drawn as a table.

Uses the saved per-question scores only; no model is called. For each model and category, the
questions are drawn again with replacement ROUNDS times, and the interval is the middle 95% of
the resulting averages. It shows how much a score depends on which questions are in the
benchmark. It does not cover the randomness of building the memories or answering again.

Writes next to this file:
    bootstrap_table1.csv    our score, interval, paper score, and whether the paper is inside
    bootstrap_table1.png    the same as a table figure (bold = paper score outside the interval)

Usage:
    python plots/locomo/reproduction/bootstrap/plot_bootstrap.py
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "analysis" / "reproduction"))
from table1 import ADVERS, CATEGORIES, PAPER, PAPER_K, RAW, advers_paper_protocol, ours

ROUNDS = 10_000
SEED = 0
MODELS = {"qwen2.5-1.5b": "Qwen2.5-1.5B", "qwen2.5-3b": "Qwen2.5-3B",
          "llama3.2-1b": "Llama-3.2-1B", "llama3.2-3b": "Llama-3.2-3B"}
METRICS = {"f1": "F1 (%)", "bleu1": "BLEU-1 (%)"}
INK, MUTED, RULE = "#1a1a1a", "#666666", "#bbbbbb"


def question_scores(model, cat):
    """(n questions, 2) array of F1 and BLEU-1, x100, from the k the paper uses."""
    result = json.loads((RAW / f"amem_{model}_k{PAPER_K[model][cat - 1]}.json").read_text())
    rows = [r for r in result["individual_results"] if r["category"] == cat]
    if cat == ADVERS:  # scored against the trap answer, one question at a time
        return np.array([advers_paper_protocol({"individual_results": [r]}) for r in rows])
    return 100 * np.array([[r["metrics"]["f1"], r["metrics"]["bleu1"]] for r in rows])


def compute():
    rng, rows = np.random.default_rng(SEED), []
    for model in MODELS:
        table1 = ours(model)
        for cat, name in enumerate(CATEGORIES, start=1):
            x = question_scores(model, cat)
            n = len(x)
            means = np.array([x[rng.integers(0, n, n)].mean(0) for _ in range(ROUNDS)])
            low, high = np.percentile(means, [2.5, 97.5], axis=0)
            for m, metric in enumerate(METRICS):
                score, paper = x[:, m].mean(), PAPER[model][cat - 1][m]
                assert abs(score - table1[cat - 1][m]) < 1e-6, (model, name, metric)
                rows.append(dict(model=model, category=name, metric=metric, questions=n,
                                 ours=round(score, 2), low=round(low[m], 2), high=round(high[m], 2),
                                 paper=paper, paper_inside=bool(low[m] <= paper <= high[m])))
    return rows


def draw(rows, path):
    cell = {(r["metric"], r["model"], r["category"]): r for r in rows}
    fig, ax = plt.subplots(figsize=(10, 6.6))
    ax.set_xlim(0, 10)
    ax.axis("off")
    cols = [3.45 + 1.42 * i for i in range(5)]
    y = 0.0

    def rule(at, color=RULE, width=0.8):
        ax.plot([0, 10], [at, at], color=color, lw=width, clip_on=False)

    rule(y, INK, 1.4)
    for metric, title in METRICS.items():
        y -= 0.62
        ax.text(0.05, y, title, weight="bold", size=11, color=INK, va="center")
        for c, name in zip(cols, CATEGORIES):
            n = cell[metric, "llama3.2-1b", name]["questions"]
            ax.text(c, y + 0.17, name, weight="bold", size=10.5, color=INK, ha="center", va="center")
            ax.text(c, y - 0.22, f"{n} questions", size=8.5, color=MUTED, ha="center", va="center")
        y -= 0.55
        rule(y, INK, 0.9)
        for i, (model, label) in enumerate(MODELS.items()):
            if i:
                rule(y)
            ax.text(0.05, y - 0.75, label, size=10.5, color=INK, va="center")
            for dy, source in ((0.32, "Ours"), (0.72, "95% interval"), (1.16, "Paper")):
                ax.text(1.55, y - dy, source, size=9.5, va="center",
                        color=MUTED if source == "95% interval" else INK)
            for c, name in zip(cols, CATEGORIES):
                r = cell[metric, model, name]
                ax.text(c, y - 0.32, f"{r['ours']:.1f}", size=10.5, color=INK, ha="center", va="center")
                ax.text(c, y - 0.72, f"[{r['low']:.1f}, {r['high']:.1f}]", size=9.5, color=MUTED,
                        ha="center", va="center")
                ax.text(c, y - 1.16, f"{r['paper']:.1f}", size=10.5, color=INK, ha="center", va="center",
                        weight="normal" if r["paper_inside"] else "bold")
            y -= 1.48
        rule(y, INK, 1.4)
    ax.set_ylim(y - 0.05, 0.05)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    rows = compute()
    with (HERE / "bootstrap_table1.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    draw(rows, HERE / "bootstrap_table1.png")
    for r in rows:
        print(*r.values(), sep="\t")
