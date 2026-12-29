"""Plots of the extension on LoCoMo with the metrics of Tables 5 and 6. Same answers as Table 1, other metrics.

Reads : results/extension/tables/table5_<tag>.csv, table6_<tag>.csv and ..._all.csv (extension/locomo/compare_metrics.py)
Writes: plots/locomo/extension/table5/ and table6/
        scores_<tag>.png   the two metrics of every version
        change_<tag>.png   change from the original with 95% margins

The plain names cover conversations 5-9, which were not used for tuning. Names ending in _all cover all 10.

Usage: python plots/locomo/extension/plot_table5_6.py [tag]      # default llama3.2-1b
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from extension_style import MODELS, SURFACE, TABLES, TEXT_1, finish, plt, read  # noqa: E402
from score_figures import CHANGE_NOTE, LEGEND, SPLITS, draw_change, draw_scores  # noqa: E402

TAG = sys.argv[1] if len(sys.argv) > 1 else "llama3.2-1b"
NAME = MODELS.get(TAG, TAG)
METRICS = {"table5": [("ROUGE-2", "rouge2_f"), ("ROUGE-L", "rougeL_f")],
           "table6": [("METEOR", "meteor"), ("SBERT similarity", "sbert_similarity")]}

for table, metrics in METRICS.items():
    names = " and ".join(metric for metric, _ in metrics)
    for suffix, scope in SPLITS.values():
        if not (TABLES / f"{table}_{TAG}{suffix}.csv").exists():
            continue
        scores = {r["version"]: r for r in read(f"{table}_{TAG}{suffix}.csv")}
        draw_scores(scores, metrics, f"Graph retrieval against the original A-Mem retrieval, {names}, {NAME}", scope,
                    HERE / table / f"scores_{TAG}{suffix}.png")
        fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), facecolor=SURFACE)
        for ax, (metric, key) in zip(axes, metrics):
            draw_change(ax, scores, f"{key}_change", f"{key}_margin95", metric)
            ax.set_title(f"{metric} change, with 95% margin", fontsize=11, color=TEXT_1, loc="left", pad=10)
        finish(fig, f"What the graph search changes in {names}, {NAME}", f"{scope}. {CHANGE_NOTE}",
               HERE / table / f"change_{TAG}{suffix}.png", LEGEND)
