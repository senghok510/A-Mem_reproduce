# Extension: hybrid retrieval with a graph over neighbouring messages

Only the search that answers questions changes; the memories are the ones built by the unchanged A-Mem code in `a_mem/`.
The settings of every version are in `experiments/configs/graph_retrieval.yaml`. Run all commands from the project folder.

| Path | What it does |
|---|---|
| `method/graph_retrieval.py` | **The method**: embeddings + BM25, then PageRank |
| `locomo/` | LoCoMo: runs, tables, ablation |
| `evermem/` | EverMemBench: build memories, answer, score |
| `adaptive_k/` | Adaptive-k, a separate extension: see the last section |
| `common.py`, `serve.sh` | Shared paths and helpers; starts the vLLM server |

## LoCoMo

```bash
extension/locomo/run_all.sh main ablation             # all runs and tables, three models; resumable
MODELS="llama3.2-1b" extension/locomo/run_all.sh main # one model
extension/locomo/run_all.sh round2                    # second round of answers
```

Tables from finished runs, without a GPU (in `results/extension/tables/`):

| Command (`.venv/bin/python -m ...`) | Writes |
|---|---|
| `extension.locomo.compare llama3.2-1b` | `table1_<model>.csv` |
| `extension.locomo.compare llama3.2-1b ablation` | `ablation_<model>_<split>.csv` |
| `extension.locomo.compare_metrics llama3.2-1b` | `table5_<model>.csv`, `table6_<model>.csv` |
| `extension.locomo.retrieval_accuracy <memories> <output.csv>` | share of the evidence messages found |
| `extension.locomo.graph_two_rounds` | `graph_two_rounds.csv` |

Table 1, 5 and 6 files without `_all` cover conversations 5-9, which were not used for tuning: **use these as the main result**.
Files with `_all` cover all 10. Figures: `python plots/locomo/extension/table1/plot_table1.py <model>`
`python plots/locomo/extension/plot_table5_6.py <model>`, and `python plots/locomo/extension/table3/plot_table3.py` (ablation, all three models).

## EverMemBench

```bash
extension/evermem/run.sh                              # first 2,500 messages of each project
LIMIT=5000 extension/evermem/run.sh                   # continues to 5,000; run the 2,500 first to keep that state
.venv/bin/python -m extension.evermem.score llama3.2-3b_n2500
.venv/bin/python plots/evermem/plot_evermem.py llama3.2-3b_n2500    # figures in plots/evermem/table1 and table3
```

The data goes in `data/evermembench/` (see `evermem/data.py`).

## Adaptive-k

Another way to change the search: the number of notes is set by the largest similarity gap instead of a fixed k.

```bash
extension/adaptive_k/run.sh                           # Qwen2.5-1.5B, then Llama-3.2-1B; resumable
RATIO=0.1 extension/adaptive_k/run.sh                 # first conversation only
.venv/bin/python -m extension.adaptive_k.compare_models   # joins the tables of finished models
```

Writes `results/extension/adaptive_k/`. Results of the finished Qwen2.5-1.5B run: `results/extension/tables/adaptive_k_qwen2.5-1.5b_*.csv`.
