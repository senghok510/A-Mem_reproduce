"""Figures of EverMemBench: our method, with and without the graph, against the original A-Mem.

Reads : results/extension/tables/evermem_<run>.csv (python -m extension.evermem.score <run>)
Writes: plots/evermem/table1/scores_<run>.png   F1 and accuracy
        plots/evermem/table1/change_<run>.png   evidence found, prompt length, and change from the original
        plots/evermem/table3/graph_<run>.png    what the graph adds to the same search without it

Usage: python plots/evermem/plot_evermem.py [run]      # default llama3.2-3b_n2500
"""

import sys
from pathlib import Path

from matplotlib.patheffects import withStroke

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from extension_style import COLOR, MODELS, SURFACE, TEXT_1, TEXT_2, bar, finish, plt, read, style  # noqa: E402

RUN = sys.argv[1] if len(sys.argv) > 1 else "llama3.2-3b_n2500"
TAG, LIMIT = RUN.rsplit("_n", 1)
NAME = MODELS.get(TAG, TAG)
VERSIONS = [("original", "original A-Mem", COLOR["original"]), ("no_graph", "ours, without the graph", COLOR["no_graph"]),
            ("graph_tuned", "ours, with the graph", COLOR["graph_tuned"])]
LEGEND = [(label, color) for _, label, color in VERSIONS]
WRITTEN = ["one fact", "several facts", "duration", "written (F1)"]             # the last one of each list is the average
CHOICE = ["constraint", "proactivity", "update", "style", "skill", "role", "multiple choice (accuracy)"]
PANELS = [("Written answers", "F1", WRITTEN), ("Multiple choice", "Accuracy", CHOICE)]
T = {(r["group"], r["version"]): r for r in read(f"evermem_{RUN}.csv")}
ALL = "all (evidence only)"
SCOPE = (f"EverMemBench, 5 projects, first {int(LIMIT):,} messages of each, {int(T[ALL, 'original']['questions']):,} questions, "
         "one run. Settings tuned on LoCoMo, not on this benchmark.")


def positions(groups: list[str]) -> list[float]:
    return [*range(len(groups) - 1), len(groups) - 0.75]  # a gap sets the average apart


def labels(groups: list[str]) -> list[str]:
    return [f"{'All' if '(' in g else g.capitalize()}\n({T[g, 'original']['questions']})" for g in groups]


def panels(height: float):
    return plt.subplots(1, 2, figsize=(14, height), width_ratios=(len(WRITTEN), len(CHOICE)), facecolor=SURFACE)


def scores() -> None:
    fig, axes = panels(5.6)
    for ax, (title, metric, groups) in zip(axes, PANELS):
        for x0, g in zip(positions(groups), groups):
            for v, (version, _, color) in enumerate(VERSIONS):
                r = T[g, version]
                bar(ax, x0 + (v - 1) * 0.27, float(r["score"]), color, 0.25)
        style(ax, "y")
        ax.set_xticks(positions(groups), labels(groups))
        ax.set_ylabel(f"{metric} (%)", fontsize=10, color=TEXT_1)
        ax.set_title(title, fontsize=11, color=TEXT_1, loc="left", pad=10)
    axes[1].axhline(25, color=TEXT_2, linewidth=1, linestyle=(0, (4, 3)), zorder=2)
    for text in axes[1].texts:  # a white edge, so that the line does not run through the numbers
        text.set(path_effects=[withStroke(linewidth=3, foreground=SURFACE)], zorder=6)
    axes[1].annotate("guessing: 25%", (1, 25), xycoords=("axes fraction", "data"), xytext=(4, 0), textcoords="offset points",
                     va="center", fontsize=8.5, color=TEXT_2, annotation_clip=False)
    finish(fig, f"Our method against the original A-Mem on EverMemBench, {NAME}",
           f"{SCOPE}\nIn brackets: number of questions.",
           HERE / f"table1/scores_{RUN}.png", LEGEND)


def changes(ax, groups: list[str], versions, reference: str) -> None:
    for x0, g in zip(positions(groups), groups):
        for v, (version, _, color) in enumerate(versions):
            y, m = (float(T[g, version][f"{k}_vs_{reference}"]) for k in ("change", "margin"))
            ax.errorbar(x0 + (v - (len(versions) - 1) / 2) * 0.25, y, m, fmt="o", color=color, markersize=8, elinewidth=2, zorder=3)
    ax.axhline(0, color=TEXT_2, linewidth=1, zorder=2)
    style(ax, "y")
    ax.set_xticks(positions(groups), labels(groups))


def change() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.8), width_ratios=(3, 4, 7), facecolor=SURFACE)
    left = axes[0]
    for v, (version, _, color) in enumerate(VERSIONS):
        r = T[ALL, version]
        left.barh(v, float(r["recall"]), 0.6, color=color, linewidth=0, zorder=3)
        left.text(float(r["recall"]) + 0.4, v, f"{float(r['recall']):.1f}%\n{int(r['tokens']):,} tokens", va="center", fontsize=9, color=TEXT_2)
    style(left, "x")
    left.set_yticks([])
    left.invert_yaxis()
    left.set_xlim(0, 27)
    left.set_xlabel("Evidence messages that the search finds (%)", fontsize=9, color=TEXT_2)
    left.set_title("Evidence found, prompt length", fontsize=11, color=TEXT_1, loc="left", pad=10)
    for ax, (title, metric, groups) in zip(axes[1:], PANELS):
        changes(ax, groups, VERSIONS[1:], "original")
        ax.set_ylabel(f"{metric} change from the original (points)", fontsize=9, color=TEXT_2)
        ax.set_title(f"{title}, change with 95% margin", fontsize=11, color=TEXT_1, loc="left", pad=10)
    finish(fig, f"What our method changes on EverMemBench, {NAME}",
           f"{SCOPE}\nA line that crosses 0 means no clear difference; margins do not cover run-to-run variation. In brackets: number of questions.",
           HERE / f"table1/change_{RUN}.png", LEGEND)


def graph() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.6), facecolor=SURFACE)
    rows = [("written (F1)", "Written answers"), ("multiple choice (accuracy)", "Multiple choice")]
    for ax, title, groups, change_key, margin_key in (
            (axes[0], "Evidence found", rows + [(ALL, "All questions")], "recall_change_vs_no_graph", "recall_margin_vs_no_graph"),
            (axes[1], "Answers (F1 or accuracy)", rows, "change_vs_no_graph", "margin_vs_no_graph")):
        for i, (g, _) in enumerate(groups):
            r = T[g, "graph_tuned"]
            y, m = float(r[change_key]), float(r[margin_key])
            ax.errorbar(y, i, xerr=m, fmt="o", color=COLOR["graph_tuned"], markersize=8, elinewidth=2, zorder=3)
            ax.text(y, i - 0.17, f"{y:+.1f} ±{m:.1f}", ha="center", va="bottom", fontsize=9, color=TEXT_2)
        ax.axvline(0, color=TEXT_2, linewidth=1, zorder=2)
        style(ax, "x")
        ax.set_yticks(range(len(groups)), [f"{label} ({T[g, 'original']['questions']})" for g, label in groups])
        ax.set_ylim(len(groups) - 0.5, -0.6)
        ax.set_xlim(-3, 7.5)
        ax.set_xlabel("Points added by the graph", fontsize=9, color=TEXT_2)
        ax.set_title(title, fontsize=11, color=TEXT_1, loc="left", pad=10)
    finish(fig, f"What the graph adds to the same search without it, EverMemBench, {NAME}",
           f"{SCOPE}\nLines: 95% margins; a line that crosses 0 means no clear difference. In brackets: number of questions.",
           HERE / f"table3/graph_{RUN}.png")


scores()
change()
graph()
