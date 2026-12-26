"""Bar plot of Table 6: our A-Mem METEOR / SBERT similarity against the paper's.

Reads : results/reproduction/tables/table6_amem.csv
        (written by experiments/reproduction/table6/run_table6.sh)
Writes: plots/table6/table6_ours_vs_paper.png

An empty cell in the CSV is a category whose run is missing. It is marked n/a, not drawn as 0.

Usage:
    python plots/table6/plot_table6.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = ROOT / "results" / "reproduction" / "tables" / "table6_amem.csv"
OUT = Path(__file__).resolve().parent / "table6_ours_vs_paper.png"

CATEGORIES = ["MultiHop", "Temporal", "OpenDom", "SingleHop", "Advers"]
# Left out of the figure: its OpenDom score needs the lost k=50 run. Still in the CSV.
EXCLUDE = {"qwen2.5-3b"}
METRICS = [("METEOR", "meteor"), ("SBERT similarity", "sbert")]

# Same colours as plots/table1/plot_table1.py, so "ours" and "paper" look alike in both figures
COLORS = {"ours": "#257de0", "paper": "#f47230"}
SURFACE, TEXT_1, TEXT_2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e8e8e8", "#cccccc"
WIDTH = 0.38


def load() -> dict[str, dict[str, dict[str, str]]]:
    """{model: {"ours": csv row, "paper": csv row}}, in file order, without EXCLUDE."""
    if not CSV_PATH.exists():
        sys.exit(f"{CSV_PATH.relative_to(ROOT)} not found; run experiments/reproduction/table6/run_table6.sh first")
    table: dict = {}
    with CSV_PATH.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["model"] not in EXCLUDE:
                table.setdefault(row["model"], {})[row["source"]] = row
    return table


def main() -> None:
    table = load()
    fig, axes = plt.subplots(len(METRICS), len(table), figsize=(5.0 * len(table), 7.0),
                             squeeze=False, facecolor=SURFACE)
    for r, (metric, key) in enumerate(METRICS):
        # one scale per metric row, so models can be compared
        top = max(float(v) for pair in table.values() for row in pair.values()
                  for c in CATEGORIES if (v := row[f"{c}_{key}"]))
        for ax, (model, pair) in zip(axes[r], table.items()):
            for source, side in (("ours", -1), ("paper", 1)):
                for i, cat in enumerate(CATEGORIES):
                    x = i + side * (WIDTH / 2 + 0.01)
                    cell = pair[source][f"{cat}_{key}"]
                    if cell:
                        ax.bar(x, float(cell), WIDTH, color=COLORS[source], linewidth=0, zorder=3)
                    ax.text(x, (float(cell) if cell else 0) + top * 0.012,
                            f"{float(cell):.1f}" if cell else "n/a",
                            ha="center", va="bottom", fontsize=7.5, color=TEXT_2, zorder=4)
            ax.set_facecolor(SURFACE)
            ax.yaxis.grid(True, color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color(AXIS)
            ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
            ax.set_xticks(range(len(CATEGORIES)), CATEGORIES, fontsize=8.5)
            ax.set_ylim(0, top * 1.12)
            if r == 0:
                ax.set_title(model, fontsize=11, color=TEXT_1, pad=10)
        axes[r][0].set_ylabel(f"{metric} (%)", fontsize=10, color=TEXT_1)

    fig.legend(handles=[Patch(facecolor=c, label=s) for s, c in COLORS.items()],
               loc="upper right", bbox_to_anchor=(0.99, 0.985), frameon=False,
               fontsize=9, labelcolor=TEXT_2, ncols=2)
    fig.suptitle("A-Mem on LoCoMo-10, Table 6 (METEOR, SBERT): our reproduction vs the paper",
                 fontsize=13, color=TEXT_1, x=0.012, ha="left", y=0.975)
    missing = [f"{m} {c}" for m, pair in table.items() for c in CATEGORIES if not pair["ours"][f"{c}_meteor"]]
    if missing:
        fig.text(0.012, 0.012, f"n/a: no result file at the paper's k for {', '.join(missing)}.",
                 fontsize=8.5, color=TEXT_2)
    fig.tight_layout(rect=(0, 0.03 if missing else 0, 1, 0.95))
    fig.savefig(OUT, dpi=200, facecolor=SURFACE)
    print(f"Wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
