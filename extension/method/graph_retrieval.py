"""Graph retrieval for A-Mem: hybrid search (embeddings + BM25), then Personalized PageRank over the links.

Specification: docs/implement-graph-retrieval.md. Only the search used to answer questions changes.
Creating, linking and evolving notes use another function (find_related_memories) and stay the same, so
memories built by the original A-Mem can be used as they are.

    1. rank all notes by embedding similarity and by BM25 over content + keywords
    2. rrf(n) = 1 / (60 + embedding_rank) + 1 / (60 + bm25_rank), ranks starting at 1
    3. starting notes: the top s by rrf, weighted by their share of the selected scores
    4. Personalized PageRank from the starting notes over the undirected links
    5. final(n) = w * minmax(rrf) + (1 - w) * minmax(ppr)
    6. return the top k notes

The defaults are that specification. Optional changes, used by the tuned version in
experiments/configs/graph_retrieval.yaml:
    query        search with the generated keywords (A-Mem's way) or with "question+keywords"
    stem         BM25 matches word forms (paint, painted) and ignores common words
    fusion       "rrf" uses ranks only; "score" adds the two min-max scores, so a clear winner stays ahead
    bm25_weight  weight of BM25 in the fusion; embeddings have weight 1
    start_power  starting weights are fused score ** start_power; higher favours the best notes
    link_weight  weight of A-Mem's links in the graph
    turn_weight  weight of extra edges between nearby messages of the same session; 0 = none
    turn_window  how far apart these messages can be; an edge over distance d weighs turn_weight / d

Usage, before any memory system answers a question:
    use_retrieval("graph")       # "original" is the default; "original_cut" is the original without linked notes
"""

from __future__ import annotations

import re
from functools import lru_cache

import networkx as nx
import numpy as np
from nltk.stem import PorterStemmer
from rank_bm25 import BM25Okapi
from sklearn.metrics.pairwise import cosine_similarity

from extension import common  # noqa: F401  (makes a_mem importable)
import test_advanced_robust  # noqa: E402
from memory_layer_robust import RobustAgenticMemorySystem, valid_link  # noqa: E402

RRF_K = 60
DEFAULTS = {"s": 5, "w": 0.6, "restart": 0.5, "query": "keywords", "stem": False,
            "fusion": "rrf", "bm25_weight": 1.0, "start_power": 1.0, "link_weight": 1.0,
            "turn_weight": 0.0, "turn_window": 1}
STOPWORDS = set("""a an the is are was were be been do does did to of in on at for and or with what when where who
    why how which has have had his her their he she it its they this that i you we my your me as by from s t m re
    ve ll d will would could can not so""".split())
ORIGINAL = RobustAgenticMemorySystem.find_related_memories_raw
ORIGINAL_QUERY = test_advanced_robust.RobustAdvancedMemAgent.generate_query_llm
stem_word = lru_cache(maxsize=None)(PorterStemmer().stem)


def tokenize(text: str, stem: bool = False) -> list[str]:
    words = re.findall(r"\w+", text.lower())
    return [stem_word(w) for w in words if w not in STOPWORDS] if stem else words


def bm25_text(note) -> str:
    """Content + keywords. The evaluation stores "Speaker Carolinesays : ...", in which BM25 cannot match
    "Caroline", so the name is separated here. The stored note does not change."""
    content = re.sub(r"^Speaker (.*?)says : ", r"Speaker \1 says : ", note.content)
    return f"{content} {' '.join(map(str, note.keywords))}"


def ranks(order: np.ndarray) -> np.ndarray:
    """Rank of each note, starting at 1, from note positions sorted best first."""
    out = np.empty(len(order), dtype=int)
    out[order] = np.arange(1, len(order) + 1)
    return out


def minmax(x: np.ndarray) -> np.ndarray:
    span = x.max() - x.min()
    return (x - x.min()) / span if span > 0 else np.zeros_like(x, dtype=float)


def fused_scores(query: str, notes: list, retriever, fusion: str = "rrf", stem: bool = False,
                 bm25_weight: float = 1.0) -> np.ndarray:
    """One score per note from embedding similarity and BM25: reciprocal rank fusion, or a sum of scores."""
    similarity = cosine_similarity([retriever.model.encode([query])[0]], retriever.embeddings)[0]
    embedding_rank = ranks(np.argsort(-similarity, kind="stable"))
    bm25 = BM25Okapi([tokenize(bm25_text(n), stem) for n in notes]).get_scores(tokenize(query, stem))
    if fusion == "score":
        return minmax(similarity) + bm25_weight * minmax(bm25)
    # many notes share no word with the query and tie at 0: order ties by embedding rank, not by age
    bm25_rank = ranks(np.lexsort((embedding_rank, -bm25)))
    return 1 / (RRF_K + embedding_rank) + bm25_weight / (RRF_K + bm25_rank)


def link_graph(notes: list, link_weight: float = 1.0, turn_weight: float = 0.0,
               turn_window: int = 1) -> nx.Graph:
    """Undirected graph over note positions, without self-links, duplicates or links to missing notes.
    Notes are stored in the order of the conversation, and messages of one session share a timestamp."""
    graph = nx.Graph()
    graph.add_nodes_from(range(len(notes)))
    if link_weight > 0:
        graph.add_edges_from(((i, int(j)) for i, note in enumerate(notes) for j in note.links
                              if valid_link(j, len(notes)) and int(j) != i), weight=link_weight)
    if turn_weight > 0:
        for d in range(1, turn_window + 1):
            for i in range(len(notes) - d):
                if notes[i].timestamp == notes[i + d].timestamp:
                    linked = graph.get_edge_data(i, i + d, {"weight": 0.0})["weight"]
                    graph.add_edge(i, i + d, weight=linked + turn_weight / d)
    return graph


def graph_search(query: str, notes: list, retriever, k: int = 10, s: int = 5, w: float = 0.6, restart: float = 0.5,
                 stem: bool = False, fusion: str = "rrf", bm25_weight: float = 1.0, start_power: float = 1.0,
                 link_weight: float = 1.0, turn_weight: float = 0.0, turn_window: int = 1) -> list[int]:
    """Positions of the top k notes, best first."""
    if not notes or k <= 0:
        return []
    if len(notes) != len(retriever.embeddings):
        raise ValueError(f"{len(notes)} notes but {len(retriever.embeddings)} embeddings")
    fused = fused_scores(query, notes, retriever, fusion, stem, bm25_weight)
    start = np.argsort(-fused, kind="stable")[:s]
    strength = fused[start] ** start_power
    if strength.sum() == 0:  # nothing matches at all
        strength = np.ones(len(start))
    weights = {int(i): float(x / strength.sum()) for i, x in zip(start, strength)}
    # networkx's alpha is the probability of following a link, so it is 1 - restart
    ppr = nx.pagerank(link_graph(notes, link_weight, turn_weight, turn_window), alpha=1 - restart,
                      personalization=weights)
    final = w * minmax(fused) + (1 - w) * minmax(np.array([ppr[i] for i in range(len(notes))]))
    return [int(i) for i in np.argsort(-final, kind="stable")[:k]]


def shown_notes(settings: dict, question: str, keywords: str, notes: list, retriever) -> list[int]:
    """Positions of the notes that a version of the config file shows to the model, in the order in which it shows them.
    For scripts that search without A-Mem's agent; use_retrieval() does the same inside A-Mem."""
    p = dict(settings)
    mode, k = p.pop("retrieval"), p.pop("k")
    query = f"{question} {keywords}" if p.pop("query", "keywords") == "question+keywords" else keywords
    if mode == "graph":
        return graph_search(query, notes, retriever, k, **p)
    shown = []
    for i in map(int, retriever.search(query, k)):  # as find_related_memories_raw: each note, then up to k + 1 linked ones
        shown.append(i)
        if mode == "original":
            shown += [int(j) for j in notes[i].links if valid_link(j, len(notes))][:k + 1]
    return shown


def format_notes(notes: list) -> str:
    """The text the original retrieval gives to the model, one line per note."""
    return "".join("talk start time:" + n.timestamp + "memory content: " + n.content +
                   "memory context: " + n.context + "memory keywords: " + str(n.keywords) +
                   "memory tags: " + str(n.tags) + "\n" for n in notes)


def use_retrieval(mode: str = "original", **params) -> None:
    """Choose how every A-Mem memory system in this process searches when it answers a question.
    params: see DEFAULTS, for "graph" only."""
    if mode not in ("original", "original_cut", "graph"):
        raise ValueError(f"unknown retrieval: {mode} (use original, original_cut or graph)")
    if unknown := set(params) - (set(DEFAULTS) if mode == "graph" else set()):
        raise ValueError(f"unknown parameters for {mode}: {sorted(unknown)}")
    p = {**DEFAULTS, **params}
    if p["s"] < 1 or not 0 <= p["w"] <= 1 or not 0 < p["restart"] <= 1:
        raise ValueError(f"need s >= 1, 0 <= w <= 1 and 0 < restart <= 1, got {p}")
    if min(p["bm25_weight"], p["link_weight"], p["turn_weight"]) < 0:
        raise ValueError(f"weights cannot be negative, got {p}")
    if p["fusion"] not in ("rrf", "score") or p["turn_window"] < 1:
        raise ValueError(f"need fusion rrf or score, and turn_window >= 1, got {p}")
    query_type = p.pop("query")
    if query_type not in ("keywords", "question+keywords"):
        raise ValueError(f"unknown query: {query_type}")

    def cut(self, query: str, k: int = 5) -> str:
        notes = list(self.memories.values())
        return format_notes([notes[i] for i in self.retriever.search(query, k)] if notes else [])

    def graph(self, query: str, k: int = 5) -> str:
        notes = list(self.memories.values())
        return format_notes([notes[i] for i in graph_search(query, notes, self.retriever, k, **p)])

    RobustAgenticMemorySystem.find_related_memories_raw = {"original": ORIGINAL, "original_cut": cut, "graph": graph}[mode]
    test_advanced_robust.RobustAdvancedMemAgent.generate_query_llm = ORIGINAL_QUERY if query_type == "keywords" else (
        lambda self, question: f"{question} {ORIGINAL_QUERY(self, question)}")
