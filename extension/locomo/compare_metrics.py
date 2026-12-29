"""Tables 5 and 6 of the paper for every retrieval version: ROUGE-2 / ROUGE-L and METEOR / SBERT similarity.

Same answers as Table 1 (compare.py), scored with other metrics, so no model is run. Advers is scored against the
trap answer with the reproduction's own code (analysis/reproduction/table5.py and table6.py).
Columns ending in _change, _margin95 and _sd: as in compare.py.

Usage: python -m extension.locomo.compare_metrics [tag]        # default llama3.2-1b
Writes results/extension/tables/table5_<tag>.csv and table6_<tag>.csv (conversations 5-9), and ..._all.csv
"""

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # SBERT on the CPU: a run may be using the GPU
os.environ.setdefault("OMP_NUM_THREADS", "2")  # the default is one thread per core of the whole machine: very slow
import numpy as np  # noqa: E402

from extension.common import SPLITS, TABLES, load_result, margin95, result_file, write_csv  # noqa: E402
from extension.locomo.compare import ORDER  # noqa: E402
import table5  # noqa: E402
import table6  # noqa: E402
from table1 import ADVERS, CATEGORIES  # noqa: E402

METRICS = [("table5", table5, ("rouge2_f", "rougeL_f"), "ROUGE-2 / ROUGE-L"),
           ("table6", table6, ("meteor", "sbert_similarity"), "METEOR / SBERT")]


def question_scores(results: list[dict]) -> np.ndarray:
    """One row per question: category, ROUGE-2, ROUGE-L, METEOR, SBERT (x100)."""
    rows = []
    for r in results:
        row = [r["category"]]
        for _, module, keys, _ in METRICS:
            row += (module.advers_paper_protocol({"individual_results": [r]}) if r["category"] == ADVERS
                    else [100 * r["metrics"][k] for k in keys])
        rows.append(row)
    return np.array(rows, float)


def main() -> None:
    tag = sys.argv[1] if len(sys.argv) > 1 else "llama3.2-1b"
    scored = {}  # (version, conversation) -> question_scores; both splits use them
    for split, (convs, suffix) in SPLITS.items():
        done = [v for v in ORDER if all(result_file(tag, v, c).exists() for c in convs)]
        if "original" not in done:
            print(f"\n=== {split}: original is not complete yet ===")
            continue
        for v in done:
            for c in convs:
                if (v, c) not in scored:
                    scored[v, c] = question_scores(load_result(tag, v, c)["individual_results"])
        table = {v: np.concatenate([scored[v, c] for c in convs]) for v in done}
        conv = np.concatenate([np.full(len(scored["original", c]), c) for c in convs])
        cat = table["original"][:, 0]
        assert all((t[:, 0] == cat).all() for t in table.values()), "versions have other questions"
        groups = [(name, cat == i + 1) for i, name in enumerate(CATEGORIES)] + [("non-Advers", cat != ADVERS)]
        for n, (name, _, keys, title) in enumerate(METRICS):
            print(f"\n=== {name}, {split}: {tag}, conversations {convs}. {title} ===")
            print(f"{'':<18}" + "".join(f"{g:>16}" for g, _ in groups))
            out = [["version"] + [f"{g}_{k}{x}" for g, _ in groups for k in keys for x in ("", "_change", "_margin95", "_sd")]]
            for v, t in table.items():
                row, line = [v], ""
                for _, mask in groups:
                    pair = []
                    for col in (1 + 2 * n, 2 + 2 * n):
                        x, d = t[mask, col], t[mask, col] - table["original"][mask, col]
                        # a conversation without questions of this category is left out
                        sd = np.std([t[mask & (conv == c), col].mean() for c in convs if (mask & (conv == c)).any()], ddof=1)
                        row += [round(float(y), 3) for y in (x.mean(), d.mean(), margin95(d), sd)]
                        pair.append(x.mean())
                    line += f"{f'{pair[0]:.2f} / {pair[1]:.2f}':>16}"
                print(f"{v:<18}{line}")
                out.append(row)
            write_csv(TABLES / f"{name}_{tag}{suffix}.csv", out)


if __name__ == "__main__":
    main()
