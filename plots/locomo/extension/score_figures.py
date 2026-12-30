"""Figures shared by Tables 1, 5 and 6 of the extension on LoCoMo: the same versions, categories and layout."""

from extension_style import COLOR, SURFACE, TEXT_1, TEXT_2, bar, finish, plt, style

# split: file name ending
SPLITS = {"held_out": "", "all": "_all"}  # conversations 5-9 (test set), all 10

GROUPS = ["MultiHop", "Temporal", "OpenDom", "SingleHop", "non-Advers", "Advers"]
LABELS = ["MultiHop", "Temporal", "OpenDom", "SingleHop", "Average\nwithout Advers", "Advers*"]  # * = scored against the trap answer: higher means misled more often
XS = [0, 1, 2, 3, 4.2, 5.4]  # gaps set the average and Advers apart
# Grey = original search, blue = graph search
VERSIONS = [("original", "original A-Mem", COLOR["original"]),
            ("graph_tuned", "graph algorithm, 10 notes", COLOR["graph_tuned"]),
            ("graph_tuned_k20", "graph algorithm, 20 notes", COLOR["graph_tuned_k20"])]
LEGEND = [(label, color) for _, label, color in VERSIONS]


def draw_scores(scores: dict, metrics: list[tuple[str, str]], path) -> None:
    """One panel per metric (name, column), one bar per version."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 8.5), facecolor=SURFACE)
    for ax, (metric, key) in zip(axes, metrics):
        for v, (version, _, color) in enumerate(VERSIONS):
            for x0, g in zip(XS, GROUPS):
                bar(ax, x0 + (v - (len(VERSIONS) - 1) / 2) * 0.26, float(scores[version][f"{g}_{key}"]), color, 0.24)
        style(ax, "y")
        ax.set_xticks(XS, LABELS)
        ax.set_ylabel(f"{metric} (%)", fontsize=10, color=TEXT_1)
    finish(fig, path, LEGEND)


def draw_change(ax, scores: dict, change: str, margin: str, metric: str) -> None:
    """Change of every version from the original, with 95% margins. change, margin: column names after the category."""
    for v, (version, _, color) in enumerate(VERSIONS[1:]):
        for x0, g in zip(XS, GROUPS):
            y, m = float(scores[version][f"{g}_{change}"]), float(scores[version][f"{g}_{margin}"])
            ax.errorbar(x0 + (v - (len(VERSIONS) - 2) / 2) * 0.2, y, m, fmt="o", color=color, markersize=8, elinewidth=2, zorder=3)
    ax.axhline(0, color=TEXT_2, linewidth=1, zorder=2)
    style(ax, "y")
    ax.set_xticks(XS, LABELS)
    ax.set_ylabel(f"{metric} change from the original (points)", fontsize=9, color=TEXT_2)
