"""Bar plot of the ablation (paper Table 3): full A-Mem against A-Mem with parts removed.

Left: ours, the average over the rounds, with one dot per round. The default model is qwen2.5-1.5b.
Right: the paper's GPT-4o-mini results. The model and k differ, so compare the pattern, not the values.

Reads : results/reproduction/tables/table3_ablation.csv
        (written by analysis/reproduction/table3.py)
Writes: plots/locomo/reproduction/table3/table3_ablation.png
For another model, both names end in _<model>, e.g. table3_ablation_llama3.2-1b.png.

Usage:
    python plots/locomo/reproduction/table3/plot_table3.py [model]
"""

from __future__ import annotations

import csv
import statistics as st
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
DEFAULT = "qwen2.5-1.5b"
NAMES = {"qwen2.5-1.5b": "Qwen2.5-1.5B", "llama3.2-1b": "Llama-3.2-1B", "llama3.2-3b": "Llama-3.2-3B"}
MODEL = sys.argv[1] if len(sys.argv) > 1 else DEFAULT
SUFFIX = "" if MODEL == DEFAULT else f"_{MODEL}"
CSV_PATH = ROOT / "results" / "reproduction" / "tables" / f"table3_ablation{SUFFIX}.csv"
OUT = Path(__file__).resolve().parent / f"table3_ablation{SUFFIX}.png"

CATEGORIES = ["MultiHop", "Temporal", "OpenDom", "SingleHop", "Advers"]
METRICS = [("F1", "f1"), ("BLEU-1", "bleu1")]
PANELS = [(MODEL, f"{NAMES.get(MODEL, MODEL)} (ours, k=10)"), ("gpt-4o-mini (paper)", "GPT-4o-mini (paper)")]
# One hue, darkest = nothing removed. Blue/orange mean ours/paper in the other figures.
VARIANTS = [("A-Mem", "full A-Mem", "#0f4a96"),
            ("w/o ME", "without evolution (w/o ME)", "#519ced"),
            ("w/o LG & ME", "without linking and evolution (w/o LG & ME)", "#84b9f3")]
SURFACE, TEXT_1, TEXT_2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e8e8e8", "#cccccc"
WIDTH = 0.27


def load() -> dict[tuple[str, str], list[dict[str, str]]]:
    """{(model, variant): one csv row per round}."""
    if not CSV_PATH.exists():
        sys.exit(f"{CSV_PATH.relative_to(ROOT)} not found; run analysis/reproduction/table3.py {MODEL} first")
    table: dict = {}
    with CSV_PATH.open(newline="") as f:
        for row in csv.DictReader(f):
            table.setdefault((row["model"], row["variant"]), []).append(row)
    return table


def main() -> None:
    table = load()
    if missing := [v for v, _, _ in VARIANTS if (MODEL, v) not in table]:
        sys.exit(f"{MODEL}: no complete run yet for {', '.join(missing)}")
    fig, axes = plt.subplots(len(METRICS), len(PANELS), figsize=(15, 8), squeeze=False, facecolor=SURFACE)
    for r, (metric, key) in enumerate(METRICS):
        # one scale per metric row, so the two models can be compared
        top = max(float(row[f"{c}_{key}"]) for rows in table.values() for row in rows for c in CATEGORIES)
        for ax, (model, title) in zip(axes[r], PANELS):
            for v, (variant, _, color) in enumerate(VARIANTS):
                for i, cat in enumerate(CATEGORIES):
                    x = i + (v - 1) * (WIDTH + 0.02)
                    vals = [float(row[f"{cat}_{key}"]) for row in table[model, variant]]
                    ax.bar(x, st.mean(vals), WIDTH, color=color, linewidth=0, zorder=3)
                    if len(vals) > 1:
                        ax.scatter([x] * len(vals), vals, s=16, color=TEXT_1, edgecolor=SURFACE,
                                   linewidth=0.7, zorder=4)
                    ax.text(x, max(vals) + top * 0.018, f"{st.mean(vals):.1f}", ha="center", va="bottom",
                            fontsize=8, color=TEXT_2, zorder=5)
            ax.set_facecolor(SURFACE)
            ax.yaxis.grid(True, color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color(AXIS)
            ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
            ax.set_xticks(range(len(CATEGORIES)), CATEGORIES, fontsize=9)
            ax.set_ylim(0, top * 1.12)
            if r == 0:
                ax.set_title(title, fontsize=11, color=TEXT_1, pad=10)
        axes[r][0].set_ylabel(f"{metric} (%)", fontsize=10, color=TEXT_1)

    handles = [Patch(facecolor=c, label=label) for _, label, c in VARIANTS]
    repeated = max(len(table[MODEL, v]) for v, _, _ in VARIANTS) > 1
    if repeated:
        handles.append(Line2D([], [], marker="o", linestyle="", color=TEXT_1, markersize=4, label="one round"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.006, 0.955), frameon=False,
               fontsize=9, labelcolor=TEXT_2, ncols=4)
    fig.suptitle("A-Mem on LoCoMo-10, ablation (Table 3): what happens when parts are removed",
                 fontsize=13, color=TEXT_1, x=0.012, ha="left", y=0.98)
    rounds = ", ".join(f"{label.split(' (')[0]} {len(table[PANELS[0][0], v])}" for v, label, _ in VARIANTS)
    fig.text(0.012, 0.012, (f"Ours: average over rounds ({rounds}). " if repeated else "Ours: one run per version. ")
             + "Advers is scored against the trap answer, "
             "so a higher score means the model was misled more often.", fontsize=8.5, color=TEXT_2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    fig.savefig(OUT, dpi=200, facecolor=SURFACE)
    print(f"Wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
