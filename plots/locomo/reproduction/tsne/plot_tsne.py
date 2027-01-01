"""t-SNE of the note embeddings, A-Mem vs base memory (no linking, no evolution), as in Figure 4 of the paper.

Qwen2.5-1.5B, the only model with both versions built on all 10 LoCoMo conversations. The figures
use run 2 and the embeddings A-Mem searches with. One map is
fitted per conversation on both versions together. tsne_amem_vs_base.png overlays the versions like
the paper (conversations 1-5); tsne_placeholder.png separates them (conversations 1-2) and marks the notes whose context is the placeholder.

t-SNE distances are not reliable, so tsne_similarity.csv measures the original embeddings on all
10 conversations and both saved runs: cosine similarity of a note to its 10 nearest notes and to
all notes, and how many notes contain A-Mem's placeholder as their context. "same_format" embeds
the notes again with one text layout, because the index stores the two versions with different ones.

Usage:
    python plots/locomo/reproduction/tsne/plot_tsne.py
"""

import csv
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.manifold import TSNE

HERE = Path(__file__).resolve().parent
A_MEM = HERE.parents[3] / "a_mem"
sys.path.insert(0, str(A_MEM))  # needed to unpickle the notes

PLACEHOLDER = "updated context sentence"
VERSIONS = {"A-Mem": "full", "Base memory": "no_lg_me"}
RUNS, FIGURE_RUN, FIGURE_CONVERSATIONS, SEED = ("run2", "run3"), "run2", (0, 1), 42
PAPER_STYLE_CONVERSATIONS = range(5)
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#6b6a66"


def load(tag, run, c):
    d = (A_MEM / f"cached_memories_ablation_qwen2.5-1.5b_{tag}_{run}"
         / "cached_memories_robust_vllm_Qwen" / "Qwen2.5-1.5B-Instruct")
    with (d / f"memory_cache_sample_{c}.pkl").open("rb") as f:
        notes = list(pickle.load(f).values())
    emb = np.load(d / f"retriever_cache_embeddings_sample_{c}.npy")
    assert len(notes) == len(emb)
    return notes, emb


def similarity(emb):
    """Mean cosine similarity to the 10 nearest notes, and to all other notes."""
    x = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    s = x @ x.T
    n = len(s)
    everyone = (s.sum() - np.trace(s)) / (n * (n - 1))
    np.fill_diagonal(s, -np.inf)
    return np.sort(s, axis=1)[:, -10:].mean(), everyone


def is_placeholder(note):
    return str(note.context).strip().strip('."[]').lower() == PLACEHOLDER


def measure():
    model, rows = SentenceTransformer("all-MiniLM-L6-v2", device="cpu"), []
    for run in RUNS:
        for name, tag in VERSIONS.items():
            for c in range(10):
                notes, emb = load(tag, run, c)
                texts = [f"content:{n.content} context:{n.context} keywords: {', '.join(map(str, n.keywords))} "
                         f"tags: {', '.join(map(str, n.tags))}" for n in notes]
                near, everyone = similarity(emb)
                near2, everyone2 = similarity(model.encode(texts, batch_size=64))
                rows.append(dict(run=run, version=name, conversation=c, notes=len(notes),
                                 placeholder_context=sum(map(is_placeholder, notes)),
                                 distinct_contexts=len({str(n.context) for n in notes}),
                                 nearest10=round(float(near), 4), all_notes=round(float(everyone), 4),
                                 nearest10_same_format=round(float(near2), 4),
                                 all_notes_same_format=round(float(everyone2), 4)))
    return rows


def draw_paper_style(path):
    """One panel per conversation with both versions on top of each other, as in the paper's Figure 4."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.6))
    axes = axes.ravel()
    for ax, c, letter in zip(axes, PAPER_STYLE_CONVERSATIONS, "abcde"):
        data = {name: load(tag, FIGURE_RUN, c)[1] for name, tag in VERSIONS.items()}
        xy = TSNE(2, perplexity=30, init="pca", metric="cosine", random_state=SEED).fit_transform(
            np.vstack(list(data.values())))
        n = len(data["A-Mem"])
        ax.scatter(*xy[n:].T, s=13, c="#e34948", alpha=0.65, linewidths=0, label="Base memory")
        ax.scatter(*xy[:n].T, s=13, c=BLUE, alpha=0.65, linewidths=0, label="A-Mem")
        ax.set_xlabel(f"({letter}) Dialogue {c + 1}", fontsize=13, labelpad=6)
        ax.tick_params(labelsize=9, colors="#666666")
        for s in ax.spines.values():
            s.set_color("#bbbbbb")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[5].axis("off")
    axes[5].legend(handles[::-1], labels[::-1], loc="center", fontsize=14, markerscale=2.2, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")


def draw(path):
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.5))
    for i, c in enumerate(FIGURE_CONVERSATIONS):
        data = {name: load(tag, FIGURE_RUN, c) for name, tag in VERSIONS.items()}
        xy = TSNE(2, perplexity=30, init="pca", metric="cosine", random_state=SEED).fit_transform(
            np.vstack([emb for _, emb in data.values()]))
        pad = 0.04 * np.ptp(xy, axis=0)
        start = 0
        for j, (name, (notes, _)) in enumerate(data.items()):
            ax, p = axes[2 * i + j], xy[start:start + len(notes)]
            start += len(notes)
            same = np.array([is_placeholder(n) for n in notes])
            for mask, color, marker in ((~same, BLUE if name == "A-Mem" else GREY, "o"), (same, ORANGE, "^")):
                ax.scatter(*p[mask].T, s=13, c=color, marker=marker, alpha=0.75, linewidths=0)
            ax.set_xlim(xy[:, 0].min() - pad[0], xy[:, 0].max() + pad[0])
            ax.set_ylim(xy[:, 1].min() - pad[1], xy[:, 1].max() + pad[1])
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color("#cccccc")
            ax.set_xlabel(f"{name}, conversation {c + 1}", fontsize=10.5, color="#1a1a1a")
    keys = [("A-Mem, any other context", BLUE, "o"),
            ("A-Mem, context is only \"updated context sentence\"", ORANGE, "^"), ("Base memory", GREY, "o")]
    fig.legend(handles=[plt.Line2D([], [], ls="", marker=m, color=k, ms=6, label=t) for t, k, m in keys],
               loc="upper center", ncol=3, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=200, facecolor="white")


if __name__ == "__main__":
    draw_paper_style(HERE / "tsne_amem_vs_base.png")
    draw(HERE / "tsne_placeholder.png")
    rows = measure()
    with (HERE / "tsne_similarity.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for run in RUNS:
        for name in VERSIONS:
            r = [x for x in rows if x["run"] == run and x["version"] == name]
            total = sum(x["notes"] for x in r)
            print(run, name, "notes", total, "placeholder", sum(x["placeholder_context"] for x in r),
                  "distinct", sum(x["distinct_contexts"] for x in r),
                  {k: round(np.mean([x[k] for x in r]), 3) for k in list(r[0])[6:]})
