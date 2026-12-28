"""Retrieval accuracy: how many of the messages that hold the answer does each version find?

LoCoMo marks these messages as evidence. Recall = share of a question's evidence messages among the notes shown
to the model, averaged over the questions. Adversarial questions are left out, because they have no valid answer.
No answers are generated. The keywords are the ones Llama-3.2-1B generated for each question.

Usage: python extension/retrieval_accuracy.py <folder with memory_cache_sample_N.pkl> [output.csv]
"""

import contextlib
import csv
import io
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import yaml

import graph_retrieval as g
from load_dataset import load_locomo_dataset
from memory_layer_robust import SimpleEmbeddingRetriever

ROOT = Path(__file__).resolve().parents[1]
CATEGORIES = {1: "MultiHop", 2: "Temporal", 3: "OpenDom", 4: "SingleHop"}
CONFIG = yaml.safe_load((ROOT / "experiments/configs/graph_retrieval.yaml").read_text())
KEYWORDS = ROOT / "results/extension/keywords_llama3.2-1b.json"


def found(settings: dict, question: str, keywords: str, notes: list, retriever) -> set[int]:
    """Positions of the notes that this version shows to the model."""
    p = dict(settings)
    mode, k = p.pop("retrieval"), p.pop("k")
    query = f"{question} {keywords}" if p.pop("query", "keywords") == "question+keywords" else keywords
    if mode == "graph":
        return set(g.graph_search(query, notes, retriever, k, **p))
    top = [int(i) for i in retriever.search(query, k)]
    if mode == "original":  # A-Mem adds at most k + 1 linked notes to each result
        top += [int(j) for i in top for j in [x for x in notes[i].links if g.valid_link(x, len(notes))][:k + 1]]
    return set(top)


def main() -> None:
    folder = Path(sys.argv[1])
    versions = {**CONFIG["versions"],
                "original, question+keywords": {"retrieval": "original", "k": 10, "query": "question+keywords"}}
    keywords = {(r["conv"], r["qa"]): r["keywords"] for r in json.loads(KEYWORDS.read_text())}
    with contextlib.redirect_stdout(io.StringIO()):
        samples = load_locomo_dataset(ROOT / "a_mem/data/locomo10.json")
        base = SimpleEmbeddingRetriever()
    rows = []  # (version, conversation, category, recall, notes shown)
    for c, sample in enumerate(samples):
        if not (folder / f"memory_cache_sample_{c}.pkl").exists():
            continue  # memories not built for this conversation
        notes = list(pickle.loads((folder / f"memory_cache_sample_{c}.pkl").read_bytes()).values())
        with contextlib.redirect_stdout(io.StringIO()):
            retriever = base.load(str(folder / f"retriever_cache_sample_{c}.pkl"),
                                  str(folder / f"retriever_cache_embeddings_sample_{c}.npy"))
        turns = [t.dia_id for session in sample.conversation.sessions.values() for t in session.turns]
        assert len(turns) == len(notes), f"conversation {c}: {len(notes)} notes for {len(turns)} messages"
        position = {d: i for i, d in enumerate(turns)}
        for q, qa in enumerate(sample.qa):
            ids = {f"D{int(a)}:{int(b)}" for text in qa.evidence for a, b in re.findall(r"D:?(\d+):(\d+)", text)}
            evidence = {position[d] for d in ids if d in position}
            if qa.category == 5 or not evidence:
                continue
            for name, settings in versions.items():
                shown = found(settings, qa.question, keywords[c, q], notes, retriever)
                rows.append((name, c, qa.category, 100 * len(evidence & shown) / len(evidence), len(shown)))

    out = [["split", "version", *CATEGORIES.values(), "all", "change_vs_original", "margin_95", "notes_shown"]]
    tuning = CONFIG["tuning"]
    for split, wanted in (("held_out", tuning["held_out"]), ("used_for_tuning", tuning["used_for_tuning"]),
                          ("all", sorted(tuning["held_out"] + tuning["used_for_tuning"]))):
        convs = [c for c in wanted if any(r[1] == c for r in rows)]
        if not convs:
            continue
        pick = lambda v, cat=None: np.array([r[3] for r in rows if r[0] == v and r[1] in convs and cat in (None, r[2])])
        print(f"\n{split}: conversations {convs}, {len(pick('original'))} questions\n{'':<30}"
              + "".join(f"{x:>11}" for x in (*CATEGORIES.values(), "all", "vs original", "notes")))
        for v in versions:
            d = pick(v) - pick("original")
            shown = np.mean([r[4] for r in rows if r[0] == v and r[1] in convs])
            vals = [pick(v, cat).mean() for cat in CATEGORIES] + [pick(v).mean()]
            margin = 1.96 * d.std(ddof=1) / len(d) ** 0.5
            print(f"{v:<30}" + "".join(f"{x:>11.1f}" for x in vals) + f"{f'{d.mean():+.1f} ±{margin:.1f}':>13}{shown:>9.1f}")
            out.append([split, v, *(round(x, 2) for x in (*vals, d.mean(), margin, shown))])
    if len(sys.argv) > 2:
        Path(sys.argv[2]).parent.mkdir(parents=True, exist_ok=True)
        with open(sys.argv[2], "w", newline="") as f:
            csv.writer(f).writerows(out)
        print(f"\nWrote {sys.argv[2]}")


if __name__ == "__main__":
    main()
