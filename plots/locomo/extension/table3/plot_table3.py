"""Ablation of the extension on LoCoMo: F1 lost when one part of the full method is removed, on three models.

Reads : results/extension/tables/ablation_<model>_held_out.csv (python -m extension.locomo.compare <model> ablation)
Writes: plots/locomo/extension/table3/ablation.png

Usage: python plots/locomo/extension/table3/plot_table3.py
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from extension_style import COLOR, MODELS, SURFACE, TEXT_1, TEXT_2, finish, one_decimal, plt, read, style  # noqa: E402

ROWS = [("no_graph", "without the graph", COLOR["graph_tuned"]), ("no_bm25", "without BM25", COLOR["graph_tuned"]),
        ("no_question", "without the question\nin the search", COLOR["graph_tuned"]), ("original", "original A-Mem", COLOR["original"])]

fig, axes = plt.subplots(1, len(MODELS), figsize=(13, 4.2), sharex=True, sharey=True, facecolor=SURFACE)
for ax, (tag, name) in zip(axes, MODELS.items()):
    table = {r["version"]: r for r in read(f"ablation_{tag}_held_out.csv")}
    for i, (version, _, color) in enumerate(ROWS):
        change, margin = (float(table[version][f"non-Advers_{k}"]) for k in ("change", "margin95"))
        ax.errorbar(change, i, xerr=margin, fmt="o", color=color, markersize=8, elinewidth=2, zorder=3)
        ax.text(change, i - 0.2, one_decimal(change, sign=True), ha="center", va="bottom", fontsize=9, color=TEXT_2)
    ax.axvline(0, color=TEXT_2, linewidth=1, zorder=2)
    style(ax, "x")
    ax.set_yticks(range(len(ROWS)), [label for _, label, _ in ROWS])
    ax.set_ylim(len(ROWS) - 0.5, -0.6)
    ax.set_xlabel("F1 change (points)", fontsize=9, color=TEXT_2)
    ax.set_title(f"{name} (full method: {one_decimal(float(table['graph_tuned']['non-Advers']))})", fontsize=11, color=TEXT_1, loc="left", pad=10)
finish(fig, "What each part brings on LoCoMo: F1 change when it is removed from our method",
       "Average F1 without Advers, conversations 5-9 (not used for tuning), 778 questions, one run per version. Lines: 95% margins.\n"
       "The losses cannot be added up, because the parts work together.", HERE / "ablation.png")
