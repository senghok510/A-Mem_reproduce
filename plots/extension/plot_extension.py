"""Plots of the extension: graph retrieval against the original A-Mem retrieval, on Table 1 questions.

Reads : results/extension/tables/table1_<tag>.csv, table1_<tag>_all.csv (extension/compare.py)
        results/extension/tables/retrieval_accuracy_<tag>_memories.csv  (extension/retrieval_accuracy.py)
Writes: plots/extension/scores_<tag>.png   F1 and BLEU-1 of every version
        plots/extension/change_<tag>.png   evidence found, and F1 change from the original with 95% margins

The plain names cover conversations 5-9, which were not used for tuning. Names ending in _all cover all 10.

Usage: python plots/extension/plot_extension.py [tag]      # default llama3.2-1b
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "results/extension/tables"
OUT = Path(__file__).resolve().parent
TAG = sys.argv[1] if len(sys.argv) > 1 else "llama3.2-1b"
NAME = {"llama3.2-1b": "Llama-3.2-1B"}.get(TAG, TAG)
# split: (file name ending, note under the plots)
SPLITS = {"held_out": ("", "LoCoMo conversations 5-9 (not used for tuning), 987 questions, one run per version"),
          "all": ("_all", "All 10 LoCoMo conversations, 1,986 questions, one run per version. "
                          "The graph settings were tuned on conversations 0-4")}

GROUPS = ["MultiHop", "Temporal", "OpenDom", "SingleHop", "non-Advers", "Advers"]
LABELS = ["MultiHop", "Temporal", "OpenDom", "SingleHop", "Average\nwithout Advers", "Advers*"]
XS = [0, 1, 2, 3, 4.2, 5.4]  # gaps set the average and Advers apart
# Grey = original search, blue = graph search
VERSIONS = [("original", "original A-Mem", "#4d4d4d"),
            ("original_cut", "original, cut to 10 notes", "#b0b0b0"),
            ("graph_spec", "graph, first design", "#a9cdf7"),
            ("graph_tuned", "graph, tuned, 10 notes", "#3d8be6"),
            ("graph_tuned_k20", "graph, tuned, 20 notes", "#0f4a96")]
SURFACE, TEXT_1, TEXT_2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e8e8e8", "#cccccc"
NOTE = "* Advers is scored against the trap answer, so a higher score means the model was misled more often."


def read(name: str) -> list[dict[str, str]]:
    with (TABLES / name).open(newline="") as f:
        return list(csv.DictReader(f))


def style(ax, grid: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(True, axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)


def finish(fig, title: str, note: str, name: str, versions=VERSIONS) -> None:
    fig.suptitle(title, fontsize=13, color=TEXT_1, x=0.012, ha="left", y=0.98)
    fig.legend(handles=[Patch(facecolor=c, label=label) for _, label, c in versions], loc="upper left",
               bbox_to_anchor=(0.006, 0.95), frameon=False, fontsize=9, labelcolor=TEXT_2, ncols=5)
    fig.text(0.012, 0.012, note, fontsize=8.5, color=TEXT_2)
    fig.tight_layout(rect=(0, 0.06, 1, 0.91))
    fig.savefig(OUT / name, dpi=200, facecolor=SURFACE)
    print(f"Wrote {(OUT / name).relative_to(ROOT)}")


def main() -> None:
    for split, (suffix, scope) in SPLITS.items():
        if (TABLES / f"table1_{TAG}{suffix}.csv").exists():
            draw(split, suffix, scope)


def draw(split: str, suffix: str, scope: str) -> None:
    scores = {r["version"]: r for r in read(f"table1_{TAG}{suffix}.csv")}
    recall = {r["version"]: r for r in read(f"retrieval_accuracy_{TAG}_memories.csv") if r["split"] == split}

    fig, axes = plt.subplots(2, 1, figsize=(14, 8.5), facecolor=SURFACE)
    for ax, metric, key in zip(axes, ("F1", "BLEU-1"), ("f1", "bleu1")):
        for v, (version, _, color) in enumerate(VERSIONS):
            for x0, g in zip(XS, GROUPS):
                x, y = x0 + (v - 2) * 0.17, float(scores[version][f"{g}_{key}"])
                ax.bar(x, y, 0.155, color=color, linewidth=0, zorder=3)
                ax.text(x, y + 0.6, f"{y:.1f}", ha="center", va="bottom", fontsize=8, color=TEXT_2)
        style(ax, "y")
        ax.set_xticks(XS, LABELS)
        ax.set_ylabel(f"{metric} (%)", fontsize=10, color=TEXT_1)
    finish(fig, f"Graph retrieval against the original A-Mem retrieval, {NAME}", f"{scope}.\n{NOTE}",
           f"scores_{TAG}{suffix}.png")

    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 6), width_ratios=(1, 1.7), facecolor=SURFACE)
    for v, (version, label, color) in enumerate(VERSIONS):
        y, notes = float(recall[version]["all"]), float(recall[version]["notes_shown"])
        left.barh(v, y, 0.65, color=color, linewidth=0, zorder=3)
        left.text(y + 1, v, f"{y:.0f}%  ({notes:.0f} notes)", va="center", fontsize=9, color=TEXT_2)
    style(left, "x")
    left.set_yticks(range(len(VERSIONS)), [label for _, label, _ in VERSIONS])
    left.invert_yaxis()
    left.set_xlim(0, 105)
    left.set_xticks(range(0, 101, 20))
    left.set_xlabel("Messages holding the answer that the search finds (%)", fontsize=9, color=TEXT_2)
    left.set_title("Evidence found (without Advers)", fontsize=11, color=TEXT_1, loc="left", pad=10)

    for v, (version, _, color) in enumerate(VERSIONS[1:]):
        for x0, g in zip(XS, GROUPS):
            x, y, m = x0 + (v - 1.5) * 0.18, *(float(scores[version][f"{g}_f1_{k}"]) for k in ("change", "margin95"))
            right.errorbar(x, y, m, fmt="o", color=color, markersize=8, elinewidth=2, zorder=3)
    right.axhline(0, color=TEXT_2, linewidth=1, zorder=2)
    style(right, "y")
    right.set_xticks(XS, LABELS)
    right.set_ylabel("F1 change from the original (points)", fontsize=9, color=TEXT_2)
    right.set_title("F1 change, with 95% margin", fontsize=11, color=TEXT_1, loc="left", pad=10)
    finish(fig, f"What the graph search changes, {NAME}",
           f"{scope}. A line that crosses 0 means no clear difference; margins do not cover run-to-run variation.\n{NOTE}",
           f"change_{TAG}{suffix}.png")


if __name__ == "__main__":
    main()
