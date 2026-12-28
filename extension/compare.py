"""Table 1 of the paper for every retrieval version: F1 / BLEU-1 per category, average ranking and token length.

Ranking, as in the paper: rank the versions in each of the five categories (1 = best) and average the five ranks.
Advers counts like the others and is scored against the trap answer, so there a high rank means misled more often;
"rank_no_advers" leaves it out. Token length: see token_length.py.
Changes are measured question by question against "original", with a 95% margin for the choice of questions.
The margin does not cover run-to-run variation.

Two splits: held_out (conversations not used for tuning) and all. A split is written once every version has
finished all of its conversations.

Usage: python extension/compare.py [tag]        # default llama3.2-1b
Reads  results/extension/raw/<tag>_<version>/conv_N.json, logs/extension/
Writes results/extension/tables/table1_<tag>.csv (held_out) and table1_<tag>_all.csv
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis" / "reproduction"))
from table1 import ADVERS, CATEGORIES, advers_paper_protocol  # noqa: E402
from token_length import token_lengths  # noqa: E402

ORDER = ["original", "original_cut", "graph_spec", "graph_tuned", "graph_tuned_k20"]
TUNING = yaml.safe_load((ROOT / "experiments/configs/graph_retrieval.yaml").read_text())["tuning"]
SPLITS = {"held_out": (TUNING["held_out"], ""), "all": (sorted(TUNING["held_out"] + TUNING["used_for_tuning"]), "_all")}


def average_rank(table: np.ndarray) -> np.ndarray:
    """table: versions x categories. Rank 1 = highest score; equal scores share the average of their ranks."""
    better = (table[None, :, :] > table[:, None, :]).sum(1)
    equal = (table[None, :, :] == table[:, None, :]).sum(1)
    return (better + (equal + 1) / 2).mean(1)


def compare(tag: str, split: str, convs: list[int], suffix: str) -> None:
    scores, questions = {}, {}  # version -> array of (category, f1, bleu1, tokens), one row per question
    for v in ORDER:
        rows, questions[v], failed = [], [], 0
        for c in convs:
            d = json.loads((ROOT / f"results/extension/raw/{tag}_{v}/conv_{c}.json").read_text())
            failed += d["llm_failures"].get("answer", 0)
            for r, tokens in zip(d["individual_results"], token_lengths(tag, v, c, d)):
                f1, bleu = (advers_paper_protocol({"individual_results": [r]}) if r["category"] == ADVERS
                            else (100 * r["metrics"]["f1"], 100 * r["metrics"]["bleu1"]))
                rows.append((r["category"], f1, bleu, tokens))
                questions[v].append((c, r["question"]))
        scores[v] = np.array(rows)
        if questions[v] != questions["original"]:
            sys.exit(f"ERROR: {v} does not cover the same questions as original")
        if failed:
            print(f"WARNING: {v}: {failed} answers failed and were scored 0")

    cat = scores["original"][:, 0]
    groups = [(name, cat == i + 1) for i, name in enumerate(CATEGORIES)] + [("non-Advers", cat != ADVERS)]
    means = np.array([[[s[mask, m].mean() for _, mask in groups[:5]] for m in (1, 2)] for s in scores.values()])
    ranks = [average_rank(means[:, 0]), average_rank(means[:, 1]),
             average_rank(means[:, 0, :4]), average_rank(means[:, 1, :4])]

    print(f"\n=== {split}: {tag}, conversations {convs}, {len(cat)} questions ===")
    print(f"{'F1 / BLEU-1':<18}" + "".join(f"{n:>16}" for n, _ in groups) + f"{'Ranking':>12}{'no Advers':>12}{'Tokens':>9}")
    out = [["version"] + [f"{n}_{m}" for n, _ in groups for m in ("f1", "bleu1", "f1_change", "f1_margin95")]
           + ["rank_f1", "rank_bleu1", "rank_no_advers_f1", "rank_no_advers_bleu1", "token_length"]]
    changes = []
    for i, (v, s) in enumerate(scores.items()):
        row, line, change = [v], "", ""
        for _, mask in groups:
            f1, bleu = s[mask, 1].mean(), s[mask, 2].mean()
            d = s[mask, 1] - scores["original"][mask, 1]
            margin = 1.96 * d.std(ddof=1) / len(d) ** 0.5
            line += f"{f'{f1:.2f} / {bleu:.2f}':>16}"
            change += f"{f'{d.mean():+.1f} ±{margin:.1f}':>16}"
            row += [round(float(x), 2) for x in (f1, bleu, d.mean(), margin)]
        r = [round(float(x[i]), 2) for x in ranks]
        tokens = round(float(s[:, 3].mean()))
        print(f"{v:<18}{line}{f'{r[0]:.1f} / {r[1]:.1f}':>12}{f'{r[2]:.1f} / {r[3]:.1f}':>12}{tokens:>9,}")
        changes.append(f"{v:<18}{change}")
        out.append(row + r + [tokens])
    print("\nF1 change from original\n" + "\n".join(changes[1:]))
    path = ROOT / "results/extension/tables" / f"table1_{tag}{suffix}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        csv.writer(f).writerows(out)
    print(f"\nWrote {path.relative_to(ROOT)}")


def main() -> None:
    tag = sys.argv[1] if len(sys.argv) > 1 else "llama3.2-1b"
    for split, (convs, suffix) in SPLITS.items():
        missing = [f"{v} {c}" for v in ORDER for c in convs
                   if not (ROOT / f"results/extension/raw/{tag}_{v}/conv_{c}.json").exists()]
        if missing:
            print(f"\n=== {split}: not complete, {len(missing)} of {len(ORDER) * len(convs)} runs missing ===")
        else:
            compare(tag, split, convs, suffix)


if __name__ == "__main__":
    main()
