"""Plots of the extension: graph retrieval against the original A-Mem retrieval, on Table 1 questions.

Reads : results/extension/tables/table1_<tag>.csv, table1_<tag>_all.csv (extension/locomo/compare.py)
        results/extension/tables/retrieval_accuracy_<tag>_memories.csv  (extension/locomo/retrieval_accuracy.py)
Writes: plots/locomo/extension/table1/scores_<tag>.png   F1 and BLEU-1 of every version
        plots/locomo/extension/table1/change_<tag>.png   evidence found, and F1 change from the original with 95% margins

The plain names cover conversations 5-9, which were not used for tuning. Names ending in _all cover all 10.

Usage: python plots/locomo/extension/table1/plot_table1.py [tag]      # default llama3.2-1b
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[2])]
from extension_style import MODELS, SURFACE, TABLES, TEXT_1, TEXT_2, finish, plt, read, style  # noqa: E402
from score_figures import CHANGE_NOTE, LEGEND, SPLITS, VERSIONS, draw_change, draw_scores  # noqa: E402

TAG = sys.argv[1] if len(sys.argv) > 1 else "llama3.2-1b"
NAME = MODELS.get(TAG, TAG)


def main() -> None:
    for split, (suffix, scope) in SPLITS.items():
        if (TABLES / f"table1_{TAG}{suffix}.csv").exists():
            draw(split, suffix, scope)


def draw(split: str, suffix: str, scope: str) -> None:
    scores = {r["version"]: r for r in read(f"table1_{TAG}{suffix}.csv")}
    recall = {r["version"]: r for r in read(f"retrieval_accuracy_{TAG}_memories.csv") if r["split"] == split}

    draw_scores(scores, [("F1", "f1"), ("BLEU-1", "bleu1")],
                f"Graph retrieval against the original A-Mem retrieval, {NAME}", scope, HERE / f"scores_{TAG}{suffix}.png")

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

    draw_change(right, scores, "f1_change", "f1_margin95", "F1")
    right.set_title("F1 change, with 95% margin", fontsize=11, color=TEXT_1, loc="left", pad=10)
    finish(fig, f"What the graph search changes, {NAME}",
           f"{scope}. {CHANGE_NOTE}",
           HERE / f"change_{TAG}{suffix}.png", LEGEND)


if __name__ == "__main__":
    main()
