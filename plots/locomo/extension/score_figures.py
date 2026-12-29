"""Figures shared by Tables 1, 5 and 6 of the extension on LoCoMo: the same versions, categories and layout."""

from extension_style import COLOR, SURFACE, TEXT_1, TEXT_2, bar, finish, plt, style

# split: (file name ending, note under the plots)
SPLITS = {"held_out": ("", "LoCoMo conversations 5-9 (not used for tuning), 987 questions, one run per version"),
          "all": ("_all", "All 10 LoCoMo conversations, 1,986 questions, one run per version. "
                          "The graph settings were tuned on conversations 0-4")}

GROUPS = ["MultiHop", "Temporal", "OpenDom", "SingleHop", "non-Advers", "Advers"]
LABELS = ["MultiHop", "Temporal", "OpenDom", "SingleHop", "Average\nwithout Advers", "Advers*"]
XS = [0, 1, 2, 3, 4.2, 5.4]  # gaps set the average and Advers apart
# Grey = original search, blue = graph search
VERSIONS = [("original", "original A-Mem", COLOR["original"]),
            ("original_cut", "original, cut to 10 notes", COLOR["original_cut"]),
            ("graph_spec", "graph, first design", COLOR["graph_spec"]),
            ("graph_tuned", "graph, tuned, 10 notes", COLOR["graph_tuned"]),
            ("graph_tuned_k20", "graph, tuned, 20 notes", COLOR["graph_tuned_k20"])]
LEGEND = [(label, color) for _, label, color in VERSIONS]
NOTE = "* Advers is scored against the trap answer, so a higher score means the model was misled more often."
CHANGE_NOTE = f"A line that crosses 0 means no clear difference; margins do not cover run-to-run variation.\n{NOTE}"


def draw_scores(scores: dict, metrics: list[tuple[str, str]], title: str, scope: str, path) -> None:
    """One panel per metric (name, column), one bar per version."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 8.5), facecolor=SURFACE)
    for ax, (metric, key) in zip(axes, metrics):
        for v, (version, _, color) in enumerate(VERSIONS):
            for x0, g in zip(XS, GROUPS):
                bar(ax, x0 + (v - 2) * 0.17, float(scores[version][f"{g}_{key}"]), color, 0.155)
        style(ax, "y")
        ax.set_xticks(XS, LABELS)
        ax.set_ylabel(f"{metric} (%)", fontsize=10, color=TEXT_1)
    finish(fig, title, f"{scope}.\n{NOTE}", path, LEGEND)


def draw_change(ax, scores: dict, change: str, margin: str, metric: str) -> None:
    """Change of every version from the original, with 95% margins. change, margin: column names after the category."""
    for v, (version, _, color) in enumerate(VERSIONS[1:]):
        for x0, g in zip(XS, GROUPS):
            y, m = float(scores[version][f"{g}_{change}"]), float(scores[version][f"{g}_{margin}"])
            ax.errorbar(x0 + (v - 1.5) * 0.18, y, m, fmt="o", color=color, markersize=8, elinewidth=2, zorder=3)
    ax.axhline(0, color=TEXT_2, linewidth=1, zorder=2)
    style(ax, "y")
    ax.set_xticks(XS, LABELS)
    ax.set_ylabel(f"{metric} change from the original (points)", fontsize=9, color=TEXT_2)
