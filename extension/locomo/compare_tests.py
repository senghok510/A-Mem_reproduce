"""Smaller tests on LoCoMo: a few versions, each compared question by question with its own reference version.

    ablation  the tuned graph with one part removed; a negative change is what this part brings
    prompt    other answer prompts (method/answer_prompt.py). "refused" is the share of Advers questions answered with
              "not mentioned" and without the trap, which is the correct answer
    dates     relative time words replaced by dates (method/dates.py). "date" is the share of Temporal answers whose
              date is right and has the year, "date_any_year" forgives a missing year (date_accuracy.py)

Run with compare.py. Writes results/extension/tables/<test>_<tag>_<split>.csv; the split used_for_tuning is included.
"""

import numpy as np

from extension.common import TABLES, load_result, margin95, write_csv
from table1 import ADVERS, CATEGORIES, advers_paper_protocol  # noqa: E402
from extension.locomo.date_accuracy import date_right  # noqa: E402

# version -> its reference; for the prompt test, the version with the same search and the old prompt
PROMPT = {"graph_tuned": "graph_tuned", "graph_speaker": "graph_tuned", "graph_speaker_check": "graph_tuned",
          "original": "original", "original_speaker_check": "original"}
DATES = {"original": "original", "original_dates": "original", "graph_tuned": "graph_tuned", "graph_dates": "graph_tuned"}
# ablation: every version is compared with the full method, so a negative change is what the removed part brings
ABLATION = {v: "graph_tuned" for v in ("graph_tuned", "no_graph", "no_bm25", "no_question", "original")}
TESTS = {"prompt": PROMPT, "dates": DATES, "ablation": ABLATION}
TEMPORAL = 2


def refused(r: dict) -> bool:
    text = str(r["prediction"]).lower()
    return "not mentioned" in text and str(r["adversarial_answer"]).lower() not in text


def date_scores(r: dict) -> tuple[float, float]:
    """Date right with the year, and with the year optional; nan for a question without a date to check."""
    if r["category"] != TEMPORAL or date_right("", r["reference"]) is None:
        return np.nan, np.nan
    return tuple(100.0 * date_right(r["prediction"], r["reference"], any_year=y) for y in (False, True))


def compare_test(test: str, tag: str, split: str, convs: list[int]) -> None:
    rows, asked = {}, {}  # version -> array of (category, f1, refused, date, date_any_year)
    for v in TESTS[test]:
        results = [r for c in convs for r in load_result(tag, v, c)["individual_results"]]
        rows[v] = np.array([(r["category"], advers_paper_protocol({"individual_results": [r]})[0], 100 * refused(r), np.nan, np.nan)
                            if r["category"] == ADVERS else (r["category"], 100 * r["metrics"]["f1"], 0, *date_scores(r))
                            for r in results])
        asked[v] = [r["question"] for r in results]
        assert asked[v] == next(iter(asked.values())), f"{v}: other questions"
    cat = rows["original"][:, 0]
    groups = [(n, cat == i + 1, 1) for i, n in enumerate(CATEGORIES)]
    groups += [("non-Advers", cat != ADVERS, 1), ("refused", cat == ADVERS, 2)]
    dated = ~np.isnan(rows["original"][:, 3])
    groups += [("date", dated, 3), ("date_any_year", dated, 4)] if test == "dates" else []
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
