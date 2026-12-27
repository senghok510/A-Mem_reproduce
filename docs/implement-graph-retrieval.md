# Task: add graph retrieval to A-Mem

Implement one new retrieval function in the A-Mem codebase. **Do not change** how notes are created, linked or evolved. 

## First, look at the code
Find where notes, embeddings and links are stored, and how the current retrieval works. Tell me briefly before editing.

## Method
For a question:

1. **Hybrid search.** Rank all notes by embedding similarity (A-Mem's own encoder) and by BM25 over content + keywords.
2. **RRF.** `rrf(n) = 1/(60 + embedding_rank) + 1/(60 + bm25_rank)`, with ranks starting at 1.
3. **Starting notes.** Take the top `s` by RRF. Weight = RRF score / sum of the selected scores.
4. **Personalized PageRank.** Run it from the starting notes over A-Mem's links. Links are undirected with weight 1. Ignore self-links, duplicates and links to missing notes.
5. **Final score.** `w * minmax(rrf) + (1 - w) * minmax(ppr)`. If all values are equal, minmax returns 0.
6. Return the top `k` notes in the format the current retrieval uses.

## Defaults
`s = 5`, `k = 10`, `w = 0.6`, restart probability `0.5` (NetworkX: `alpha = 0.5`)

## Requirements
- Put it in a new file, such as `graph_retrieval.py`.
- Add an option to switch between the original and the new retrieval. Keep the original as default.
- Use `rank_bm25` and `networkx`
- Handle no notes, fewer than `s` notes, and no links.
