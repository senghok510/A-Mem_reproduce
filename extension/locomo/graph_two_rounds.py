"""What the graph adds on LoCoMo, over two rounds of answers: graph_tuned minus no_graph, question by question.

Both rounds use the same memories; only the answers were generated again. The two rounds of a question are averaged before
the comparison, so the 95% margin (1.96 sd / sqrt(n)) covers the choice of questions. "conv" columns: the same change with
every conversation as one value, and in how many conversations the graph helps. Advers is scored against the trap answer.

Usage: python -m extension.locomo.graph_two_rounds      # writes results/extension/tables/graph_two_rounds.csv
"""

import numpy as np

from extension.common import SPLITS, TABLES, load_result, margin95, write_csv
from table1 import ADVERS, CATEGORIES, advers_paper_protocol  # noqa: E402

TAGS = ["llama3.2-1b", "llama3.2-3b", "qwen2.5-1.5b"]


def scores(tag: str, version: str, convs: list[int]) -> tuple[np.ndarray, list]:
    rows, asked = [], []
    for c in convs:
        for r in load_result(tag, version, c)["individual_results"]:
            f1 = advers_paper_protocol({"individual_results": [r]})[0] if r["category"] == ADVERS else 100 * r["metrics"]["f1"]
            rows.append((c, r["category"], f1, not str(r["prediction"]).strip()))
            asked.append((c, r["question"]))
    return np.array(rows, float), asked


def main() -> None:
    out = []
    for split, (convs, _) in SPLITS.items():
        for tag in TAGS:
            runs = {(v, n): scores(tag if n == 1 else f"{tag}_run2", v, convs)
                    for v in ("original", "no_graph", "graph_tuned") for n in (1, 2)}
            first, asked = runs["no_graph", 1]
            assert all(a == asked for _, a in runs.values()), f"{tag}: rounds have other questions"
            empty = sum(int(r[:, 3].sum()) for r, _ in runs.values())
            f1 = {k: r[:, 2] for k, (r, _) in runs.items()}
            mean = {v: (f1[v, 1] + f1[v, 2]) / 2 for v in ("original", "no_graph", "graph_tuned")}
            conv, cat = first[:, 0], first[:, 1]
            groups = [("average without Advers", cat != ADVERS)] + [(n, cat == i + 1) for i, n in enumerate(CATEGORIES)]
            for name, m in groups:
                d = mean["graph_tuned"][m] - mean["no_graph"][m]
                per = np.array([d[conv[m] == c].mean() for c in convs if (conv[m] == c).any()])
                row = {"split": split, "model": tag, "group": name, "questions": int(m.sum()), "empty_answers": empty}
                for v in ("original", "no_graph", "graph_tuned"):
                    row.update({f"{v}_round{n}": round(f1[v, n][m].mean(), 1) for n in (1, 2)})
                row.update({f"graph_adds_round{n}": round((f1["graph_tuned", n] - f1["no_graph", n])[m].mean(), 1) for n in (1, 2)})
                row.update(graph_adds=round(d.mean(), 1), margin=round(margin95(d), 1), conv_mean=round(per.mean(), 1),
                           conv_margin=round(margin95(per), 1), conv_better=f"{(per > 0).sum()} of {len(per)}")
                out.append(row)
                print(" ".join(f"{k}={v}" for k, v in row.items()))
    write_csv(TABLES / "graph_two_rounds.csv", out)


if __name__ == "__main__":
    main()
