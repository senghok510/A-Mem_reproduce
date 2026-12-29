"""Plot our A-Mem Table 1 reproduction against the paper's reported numbers.

Reads the same result files as analysis/reproduction/table1.py and reuses its PAPER / PAPER_K
tables, so the two stay in step: a model appears here exactly when table1.py can
print its row. A score whose run is lost but is recorded in table1.SAVED is drawn and marked
with an asterisk.

Writes to plots/locomo/reproduction/table1/:
    table1_ours_vs_paper.png   grouped columns, ours vs paper, metric x model
    table1_delta.png           diverging bars, ours - paper
    table1_plotted.csv         every plotted value, with provenance and flags

Usage:
    python plots/locomo/reproduction/table1/plot_table1.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "analysis" / "reproduction"))
import table1  # noqa: E402  (PAPER, PAPER_K, CATEGORIES, ours, RAW)

OUT_DIR = Path(__file__).resolve().parent

# A run whose answer-generation failed this often is not a measurement. The qwen2.5-3b
# k=50 run hit it: every prompt exceeded --max-model-len 8192, so 1900/1986 answers
# were empty and every category collapsed to ~1%.
ANSWER_FAILURE_LIMIT = 0.10

# --- palette: dataviz reference instance, light mode, slots 1-2 (validated adjacent pair) ---
OURS = "#257de0"      # categorical slot 1, blue
PAPER = "#f47230"     # categorical slot 2, orange
POS = "#257de0"       # diverging pole: ours above paper
NEG = "#ec4647"       # diverging pole: ours below paper
MUTED = "#b0b0b0"     # de-emphasis, for flagged cells
SURFACE = "#ffffff"
TEXT_1 = "#191919"
TEXT_2 = "#666666"
GRID = "#e8e8e8"
AXIS = "#cccccc"


def is_saved(model: str, cat_idx: int) -> bool:
    """True if this score comes from table1.SAVED because its run is lost."""
    return table1.uses_saved(model, cat_idx + 1)


def saved_note(rows: dict) -> str:
    """Footnote for the asterisks, or an empty string if no plotted score needs one."""
    cells = [f"{m} {table1.CATEGORIES[i]}" for m in rows
             for i in range(len(table1.CATEGORIES)) if is_saved(m, i)]
    return f"* {', '.join(cells)}: saved score, predictions lost" if cells else ""


def category_labels(model: str) -> list[str]:
    return [c + ("*" if is_saved(model, i) else "") for i, c in enumerate(table1.CATEGORIES)]


def answer_failure_rate(model: str, k: int) -> float | None:
    """Share of questions whose answer call failed in that run; None if the run is lost."""
    path = table1.RAW / f"amem_{model}_k{k}.json"
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    total = d.get("total_questions") or 0
    failures = (d.get("llm_failures") or {}).get("answer", 0)
    return failures / total if total else 0.0


def collect() -> tuple[dict, dict]:
    """{model: [(f1, bleu1), ...]} for complete models, and {(model, cat_idx): rate} flags."""
    rows, flags = {}, {}
    for model in table1.PAPER_K:
        mine = table1.ours(model, allow_saved=True)
        if mine is None:
            continue
        rows[model] = mine
        for cat_idx, k in enumerate(table1.PAPER_K[model]):
            rate = answer_failure_rate(model, k)
            if rate is not None and rate > ANSWER_FAILURE_LIMIT:
                flags[(model, cat_idx)] = rate
    return rows, flags


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.grid(False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)


def plot_grouped(rows: dict, flags: dict) -> Path:
    """Grouped columns: ours vs paper, one panel per (metric, model)."""
    models = list(rows)
    metrics = [("F1", 0), ("BLEU-1", 1)]
    fig, axes = plt.subplots(
        len(metrics), len(models), figsize=(5.0 * len(models), 7.0),
        squeeze=False, facecolor=SURFACE,
    )
    xs = range(len(table1.CATEGORIES))
    width = 0.38

    for r, (metric_name, j) in enumerate(metrics):
        # one scale per metric row: small multiples are only comparable on a shared axis
        row_max = max(max(v[j] for v in rows[m]) for m in models)
        row_max = max(row_max, max(max(p[j] for p in table1.PAPER[m]) for m in models))

        for c, model in enumerate(models):
            ax = axes[r][c]
            style(ax)
            mine = [v[j] for v in rows[model]]
            theirs = [v[j] for v in table1.PAPER[model]]

            # 0.02 of a slot between the pair: the surface gap, at this scale
            ours_colors = [MUTED if (model, i) in flags else OURS for i in xs]
            ax.bar([x - width / 2 - 0.01 for x in xs], mine, width,
                   color=ours_colors, linewidth=0, zorder=3)
            ax.bar([x + width / 2 + 0.01 for x in xs], theirs, width,
                   color=PAPER, linewidth=0, zorder=3)

            # A flagged bar is drawn at its true height (near zero) - nothing is invented.
            # An open slot the full height of the panel marks the place and says why.
            for i in xs:
                if (model, i) in flags:
                    ax.bar(i - width / 2 - 0.01, row_max, width,
                           facecolor="none", edgecolor=MUTED, hatch="///",
                           linewidth=0.8, zorder=2)
                    ax.annotate(
                        f"k={table1.PAPER_K[model][i]} run\nfailed, excluded",
                        xy=(i - width / 2 - 0.01, row_max * 0.52),
                        fontsize=7.5, color=TEXT_2, ha="center", va="bottom",
                        linespacing=1.4,
                    )

            ax.set_xticks(list(xs))
            ax.set_xticklabels(category_labels(model), fontsize=8.5)
            ax.set_ylim(0, row_max * 1.12)
            if c == 0:
                ax.set_ylabel(metric_name, fontsize=10, color=TEXT_1)
            if r == 0:
                ax.set_title(model, fontsize=11, color=TEXT_1, pad=10)

    fig.legend(
        handles=[Patch(facecolor=OURS, label="ours"),
                 Patch(facecolor=PAPER, label="paper")],
        loc="upper right", bbox_to_anchor=(0.99, 0.985), frameon=False,
        fontsize=9, labelcolor=TEXT_2, ncols=2,
    )
    fig.suptitle("A-Mem on LoCoMo-10: our reproduction vs the paper",
                 fontsize=13, color=TEXT_1, x=0.012, ha="left", y=0.975)
    fig.text(0.012, 0.012, saved_note(rows), fontsize=9, color=TEXT_2, ha="left")
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    path = OUT_DIR / "table1_ours_vs_paper.png"
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return path


def plot_delta(rows: dict, flags: dict) -> Path:
    """Diverging bars: ours - paper, one panel per (metric, model)."""
    models = list(rows)
    metrics = [("F1", 0), ("BLEU-1", 1)]
    fig, axes = plt.subplots(
        len(metrics), len(models), figsize=(5.0 * len(models), 7.0),
        squeeze=False, facecolor=SURFACE,
    )
    ys = list(range(len(table1.CATEGORIES)))[::-1]  # first category at the top

    # one scale for every panel: a -4 gap and a +42 gap must not look alike
    span = max(
        (abs(rows[m][i][j] - table1.PAPER[m][i][j])
         for _, j in metrics
         for m in models
         for i in range(len(table1.CATEGORIES))
         if (m, i) not in flags),
        default=1.0,
    ) or 1.0

    for r, (metric_name, j) in enumerate(metrics):
        for c, model in enumerate(models):
            ax = axes[r][c]
            style(ax)
            ax.yaxis.grid(False)
            ax.xaxis.grid(True, color=GRID, linewidth=0.8)
            deltas = [v[j] - p[j] for v, p in zip(rows[model], table1.PAPER[model])]

            for i, (y, d) in enumerate(zip(ys, deltas)):
                if (model, i) in flags:
                    # no bar: the delta is an artefact of a failed run, not a gap
                    ax.annotate("excluded — run failed", xy=(0, y), fontsize=8,
                                color=TEXT_2, va="center", ha="left",
                                xytext=(6, 0), textcoords="offset points", style="italic")
                    continue
                ax.barh(y, d, 0.56, zorder=3, linewidth=0, color=POS if d >= 0 else NEG)
                ax.annotate(
                    f"{d:+.1f}", xy=(d, y), fontsize=8, color=TEXT_2,
                    va="center", ha="left" if d >= 0 else "right",
                    xytext=(4 if d >= 0 else -4, 0), textcoords="offset points",
                )

            ax.axvline(0, color=TEXT_2, linewidth=1.0, zorder=4)
            ax.set_yticks(ys)
            ax.set_yticklabels(category_labels(model), fontsize=8.5)
            ax.set_xlim(-span * 1.35, span * 1.35)
            if c == 0:
                ax.set_ylabel(metric_name, fontsize=10, color=TEXT_1)
            if r == 0:
                ax.set_title(model, fontsize=11, color=TEXT_1, pad=10)

    fig.suptitle("Gap to the paper (ours − paper, points)",
                 fontsize=13, color=TEXT_1, x=0.012, ha="left", y=0.975)
    fig.text(0.012, 0.935, "blue: above the paper   ·   red: below",
             fontsize=9, color=TEXT_2, ha="left")
    fig.text(0.012, 0.012, saved_note(rows), fontsize=9, color=TEXT_2, ha="left")
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    path = OUT_DIR / "table1_delta.png"
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return path


def write_csv(rows: dict, flags: dict) -> Path:
    """The table view: every plotted number, its source file, and why a cell is flagged."""
    path = OUT_DIR / "table1_plotted.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "category", "source_k", "metric", "ours", "paper",
                    "delta", "answer_failure_rate", "flagged", "saved_score"])
        for model, mine in rows.items():
            for i, cat in enumerate(table1.CATEGORIES):
                k = table1.PAPER_K[model][i]
                rate = answer_failure_rate(model, k)
                for name, j in (("f1", 0), ("bleu1", 1)):
                    w.writerow([
                        model, cat, k, name,
                        round(mine[i][j], 2), round(table1.PAPER[model][i][j], 2),
                        round(mine[i][j] - table1.PAPER[model][i][j], 2),
                        "" if rate is None else round(rate, 4), (model, i) in flags, is_saved(model, i),
                    ])
    return path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, flags = collect()
    if not rows:
        sys.exit("No complete model yet: each model needs a run for every k in PAPER_K.")

    print("Plotting:", ", ".join(rows))
    for (model, cat_idx), rate in sorted(flags.items()):
        print(f"  FLAGGED {model} / {table1.CATEGORIES[cat_idx]} "
              f"(k={table1.PAPER_K[model][cat_idx]}): "
              f"{rate:.1%} of answer calls failed - cell is not a measurement")
    for path in (plot_grouped(rows, flags), plot_delta(rows, flags), write_csv(rows, flags)):
        print("Wrote", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
