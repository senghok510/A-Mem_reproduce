"""Plot the LoCoMo category-5 (Adversarial) score under both scoring protocols.

Why this figure exists
----------------------
The Advers column in `table1_ours_vs_paper.png` is NOT comparable to the paper by
default. Upstream's `legacy_c5_reference` flag defaults to False, which scores a
category-5 answer against the string "Not mentioned in the conversation"; the paper
scored it against the *adversarial* answer -- the plausible-but-wrong answer the
question is designed to bait. A model that correctly refuses the bait therefore
scores near 0 under the paper's protocol and near 100 under upstream's default.

Both numbers are computed here from the same stored predictions -- no re-inference --
using upstream's own metric functions, so the only thing that changes between the two
bars is which string is used as the reference.

Reads : results/reproduction/raw/amem_<model>_k<k>.json   (needs `individual_results`)
Writes: plots/locomo/reproduction/advers_protocol/advers_protocol.png
        plots/locomo/reproduction/advers_protocol/advers_protocol.csv

Usage:
    python plots/locomo/reproduction/advers_protocol/plot_advers_protocol.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "analysis" / "reproduction"))
sys.path.insert(0, str(ROOT / "a_mem"))
import table1  # noqa: E402  (PAPER, PAPER_K, RAW)
from utils import calculate_bleu_scores, simple_tokenize  # noqa: E402  (upstream's own)

OUT_DIR = Path(__file__).resolve().parent
ADVERS = 5  # LoCoMo category id; index 4 in table1.CATEGORIES

# --- palette: dataviz reference instance, light mode, categorical slots 1/3/2 ---
# The first three slots are the all-pairs-validated subset in both modes.
AS_RUN = "#257de0"   # slot 1, blue   -- upstream default reference
LEGACY = "#00b894"   # slot 3, aqua   -- the paper's reference
PAPER = "#f47230"    # slot 2, orange -- the paper's reported number
SURFACE = "#ffffff"
TEXT_1 = "#191919"
TEXT_2 = "#666666"
GRID = "#e8e8e8"
AXIS = "#cccccc"

SERIES = [
    ("ours — upstream default (ref: “Not mentioned…”)", AS_RUN),
    ("ours — paper protocol (ref: adversarial answer)", LEGACY),
    ("paper, as reported", PAPER),
]


def token_f1(prediction: str, reference: str) -> float:
    """Upstream's token-set F1, lifted verbatim from utils.calculate_metrics."""
    pred = set(simple_tokenize(prediction))
    ref = set(simple_tokenize(reference))
    if not pred or not ref:
        return 0.0
    common = pred & ref
    precision = len(common) / len(pred)
    recall = len(common) / len(ref)
    return 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0


def rescore(model: str) -> tuple[tuple[float, float], tuple[float, float]]:
    """(f1, bleu1) for category 5 under (upstream default, paper protocol), x100."""
    k = table1.PAPER_K[model][ADVERS - 1]
    path = table1.RAW / f"amem_{model}_k{k}.json"
    rows = [r for r in json.loads(path.read_text())["individual_results"] if r["category"] == ADVERS]
    out = []
    for key in ("reference", "adversarial_answer"):
        f1s, bleus = [], []
        for r in rows:
            pred, ref = r.get("prediction") or "", r.get(key) or ""
            f1s.append(token_f1(pred, ref))
            bleus.append(calculate_bleu_scores(pred, ref)["bleu1"] if pred and ref else 0.0)
        out.append((100 * sum(f1s) / len(f1s), 100 * sum(bleus) / len(bleus)))
    return out[0], out[1]


def main() -> None:
    models = [m for m in table1.PAPER_K if (table1.RAW / f"amem_{m}_k{table1.PAPER_K[m][ADVERS - 1]}.json").exists()]
    if not models:
        print("No result files with an Advers row found in results/reproduction/raw/.")
        return
    print("Rescoring category 5 for:", ", ".join(models))

    data = {}  # model -> list of 3 (f1, bleu1) tuples, in SERIES order
    for m in models:
        as_run, legacy = rescore(m)
        paper = tuple(table1.PAPER[m][ADVERS - 1])
        data[m] = [as_run, legacy, paper]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), facecolor=SURFACE)
    top = max(v for m in models for pair in data[m] for v in pair)
    ymax = 10 * (int(top // 10) + 2)

    for col, (metric_name, j) in enumerate([("F1", 0), ("BLEU-1", 1)]):
        ax = axes[col]
        ax.set_facecolor(SURFACE)
        width = 0.26
        for s, (label, color) in enumerate(SERIES):
            xs = [i + (s - 1) * (width + 0.015) for i in range(len(models))]
            vals = [data[m][s][j] for m in models]
            ax.bar(xs, vals, width, color=color, zorder=3,
                   label=label if col == 0 else None)
            for x, v in zip(xs, vals):
                ax.text(x, v + ymax * 0.015, f"{v:.1f}", ha="center", va="bottom",
                        fontsize=8.5, color=TEXT_2, zorder=4)

        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(models, fontsize=10, color=TEXT_1)
        ax.set_ylim(0, ymax)
        ax.set_title(metric_name, fontsize=12, color=TEXT_1, pad=10)
        ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
        ax.tick_params(colors=TEXT_2, length=0)

    fig.suptitle("LoCoMo category 5 (Adversarial): the score depends on which reference you use",
                 fontsize=15, color=TEXT_1, x=0.012, ha="left", y=0.975)
    fig.text(0.012, 0.915,
             "Same predictions, same metric code, two reference strings. Upstream's default rewards refusing the "
             "bait;\nthe paper's protocol rewards falling for it. Only the aqua bar is comparable to the orange one.",
             fontsize=10, color=TEXT_2, ha="left", va="top")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.012, 0.005),
               frameon=False, fontsize=9.5, labelcolor=TEXT_2, ncol=3, handlelength=1.2,
               columnspacing=2.2)
    fig.tight_layout(rect=[0, 0.07, 1, 0.84])

    png = OUT_DIR / "advers_protocol.png"
    fig.savefig(png, dpi=150, facecolor=SURFACE)
    print(f"Wrote {png.relative_to(ROOT)}")

    csv_path = OUT_DIR / "advers_protocol.csv"
    with csv_path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "source_k", "protocol", "f1", "bleu1"])
        for m in models:
            k = table1.PAPER_K[m][ADVERS - 1]
            for (label, _), (f1v, bl) in zip(SERIES, data[m]):
                w.writerow([m, k if "paper, as reported" not in label else "", label,
                            f"{f1v:.2f}", f"{bl:.2f}"])
    print(f"Wrote {csv_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
