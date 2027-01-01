"""Smaller tests on LoCoMo: a few versions, each compared question by question with its own reference version.

    ablation  the tuned graph with one part removed; a negative change is what this part brings. "refused" is the share of Advers
              questions answered with "not mentioned" and without the trap, which is the correct answer

Run with compare.py. Writes results/extension/tables/<test>_<tag>_<split>.csv; the split used_for_tuning is included.
"""

import numpy as np

from extension.common import TABLES, load_result, margin95, write_csv
from table1 import ADVERS, CATEGORIES, advers_paper_protocol  # noqa: E402

# ablation: every version is compared with the full method, so a negative change is what the removed part brings
ABLATION = {v: "graph_tuned" for v in ("graph_tuned", "no_graph", "no_bm25", "no_question", "original")}
TESTS = {"ablation": ABLATION}  # test -> {version: its reference}


def refused(r: dict) -> bool:
    text = str(r["prediction"]).lower()
    return "not mentioned" in text and str(r["adversarial_answer"]).lower() not in text


def compare_test(test: str, tag: str, split: str, convs: list[int]) -> None:
    rows, asked = {}, {}  # version -> array of (category, f1, refused)
    for v in TESTS[test]:
        results = [r for c in convs for r in load_result(tag, v, c)["individual_results"]]
        rows[v] = np.array([(r["category"], advers_paper_protocol({"individual_results": [r]})[0], 100 * refused(r))
                            if r["category"] == ADVERS else (r["category"], 100 * r["metrics"]["f1"], 0)
                            for r in results])
        asked[v] = [r["question"] for r in results]
        assert asked[v] == next(iter(asked.values())), f"{v}: other questions"
    cat = rows["original"][:, 0]
    groups = [(n, cat == i + 1, 1) for i, n in enumerate(CATEGORIES)]
    groups += [("non-Advers", cat != ADVERS, 1), ("refused", cat == ADVERS, 2)]
    print(f"\n=== {test} test, {split}: {tag}, conversations {convs}, {len(cat)} questions. F1 (change, 95% margin) ===")
    print(f"{'':<24}" + "".join(f"{n:>19}" for n, _, _ in groups))
    out = [["version"] + [f"{n}{x}" for n, _, _ in groups for x in ("", "_change", "_margin95")]]
    for v, base in TESTS[test].items():
        line, row = f"{v:<24}", [v]
        for _, mask, col in groups:
            x, d = rows[v][mask, col], rows[v][mask, col] - rows[base][mask, col]
            margin = margin95(d)
            line += f"{f'{x.mean():.1f}' if v == base else f'{x.mean():.1f} ({d.mean():+.1f} ±{margin:.1f})':>19}"
            row += [round(float(y), 3) for y in (x.mean(), d.mean(), margin)]
        print(line)
        out.append(row)
    write_csv(TABLES / f"{test}_{tag}_{split}.csv", out)
