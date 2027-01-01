# A-Mem: reproduction and extension

Reproduction of *A-Mem: Agentic Memory for LLM Agents* (Xu et al., 2025,
[arXiv:2502.12110](https://arxiv.org/abs/2502.12110)) on LoCoMo, plus two extensions of its memory search:

- **Graph retrieval**: embeddings + BM25, then PageRank over neighbouring messages. Tested on LoCoMo and EverMemBench.
- **Adaptive-k**: the number of retrieved notes follows the largest similarity gap
  ([Taguchi et al., EMNLP 2025](https://aclanthology.org/2025.emnlp-main.1017.pdf)). Tested on LoCoMo.

The authors' code in `a_mem/` is unmodified. Run every command below from the project folder.

## Setup

Needs Linux, an NVIDIA GPU with about 16 GB, and [uv](https://docs.astral.sh/uv/).

```bash
uv python install 3.12                              # this Python ships Python.h, which vLLM needs
uv venv --managed-python --python 3.12 .venv
uv pip install -r requirements.txt
cp .env.example .env                                # then put your Hugging Face token in it: HF_TOKEN=...
```

- Accept Meta's licence on Hugging Face for the `meta-llama/Llama-3.2-*` models, or vLLM stops with `GatedRepoError: 401`.
- LoCoMo is included (`a_mem/data/locomo10.json`). EverMemBench is downloaded [below](#evermembench).

## Quick check: rebuild the tables and figures without a GPU

The predictions are in git, so this recomputes every score from them. No model is run.

```bash
# Reproduction: Tables 1, 3, 5, 6
.venv/bin/python analysis/reproduction/table1.py
.venv/bin/python analysis/reproduction/table3.py
experiments/reproduction/table5/run_table5.sh
experiments/reproduction/table6/run_table6.sh
for t in 1 3 5 6; do .venv/bin/python plots/locomo/reproduction/table$t/plot_table$t.py; done

# Graph retrieval on LoCoMo: Tables 1, 5, 6 and the ablation
for m in llama3.2-1b llama3.2-3b qwen2.5-1.5b; do
    .venv/bin/python -m extension.locomo.compare $m
    .venv/bin/python -m extension.locomo.compare $m ablation
    .venv/bin/python -m extension.locomo.compare_metrics $m
    .venv/bin/python plots/locomo/extension/table1/plot_table1.py $m
    .venv/bin/python plots/locomo/extension/plot_table5_6.py $m
done
.venv/bin/python plots/locomo/extension/table3/plot_table3.py
.venv/bin/python -m extension.locomo.graph_two_rounds
```

EverMemBench can be rescored the same way, but needs its data first: see [below](#evermembench).

## Reproduce each result from scratch

Each script starts its own vLLM server, stops it at the end, and can be restarted: finished conversations are skipped.
**Results already in `results/` count as finished.** To really run a model again, first move its result files away.

Building the memories takes most of the time: about 18 hours for one model on an NVIDIA A2 when conversations run one by one.
Scripts marked ∥ run 5 conversations at a time and need about 32 GB of RAM (`JOBS=2` lowers this).

### Reproduction of the paper

| Result | Command | Output |
|---|---|---|
| **Table 1** (F1, BLEU-1): Qwen2.5-1.5B, Qwen2.5-3B, Llama-3.2-1B | `RUN_OPENAI=0 experiments/reproduction/table1/run_all_experiments.sh` | `results/reproduction/tables/table1_amem.csv` |
| Table 1: Llama-3.2-3B ∥ | `experiments/reproduction/table1/run_llama3b_parallel.sh` | same |
| Table 1: Qwen2.5-3B, OpenDom at k=50 ∥ | `experiments/reproduction/table1/run_qwen3b_opendom.sh` | same |
| **Table 3** (ablation): Qwen2.5-1.5B ∥ | see below | `results/reproduction/tables/table3_ablation.csv` |
| **Table 5** (ROUGE-2, ROUGE-L) | `experiments/reproduction/table5/run_table5.sh` | `results/reproduction/tables/table5_amem.csv` |
| **Table 6** (METEOR, SBERT) | `experiments/reproduction/table6/run_table6.sh` | `results/reproduction/tables/table6_amem.csv` |

**Table 1, from scratch:** run the Llama-3.2-3B and Qwen2.5-3B k=50 scripts **first**. `run_all_experiments.sh` covers these
two as well, but with an 8,192-token limit, which is too small for k=50: most answers come back empty. It skips them when
their result files already exist.

```bash
experiments/reproduction/table1/run_llama3b_parallel.sh
experiments/reproduction/table1/run_qwen3b_opendom.sh
RUN_OPENAI=0 experiments/reproduction/table1/run_all_experiments.sh
.venv/bin/python plots/locomo/reproduction/table1/plot_table1.py
```

**Table 3:** round 1 compares with the Table 1 run of the same model, so run Table 1 first.

```bash
ROUND=1 VARIANTS="no_lg_me no_me" experiments/reproduction/table3/run_ablation.sh    # Qwen2.5-1.5B
ROUND=2 experiments/reproduction/table3/run_ablation.sh
ROUND=3 experiments/reproduction/table3/run_ablation.sh
.venv/bin/python plots/locomo/reproduction/table3/plot_table3.py

MODEL=meta-llama/Llama-3.2-3B-Instruct TAG=llama3.2-3b MAX_LEN=32768 ROUND=1 \
    VARIANTS="no_lg_me no_me" experiments/reproduction/table3/run_ablation.sh        # Llama-3.2-3B
.venv/bin/python plots/locomo/reproduction/table3/plot_table3.py llama3.2-3b
```

**Tables 5 and 6** score the Table 1 answers with other metrics, so they need no GPU.

The paper's GPT rows were not run. With `OPENAI_API_KEY` in `.env`, `RUN_LOCAL=0 experiments/reproduction/table1/run_all_experiments.sh`
runs them; this costs money.

### Extension 1: graph retrieval

Details: [extension/README.md](extension/README.md). Settings: `experiments/configs/graph_retrieval.yaml`.

#### LoCoMo

Takes the memories of Llama-3.2-3B from Table 1 and of Qwen2.5-1.5B from Table 3 (round 2) if they exist, and builds the rest.

```bash
extension/locomo/run_all.sh main ablation       # ∥ three models: Tables 1, 5, 6, evidence found, ablation
extension/locomo/run_all.sh round2              # ∥ second round of answers, for run-to-run variation
.venv/bin/python -m extension.locomo.graph_two_rounds
```

One model only: `MODELS="llama3.2-1b" extension/locomo/run_all.sh main`. Tables go to `results/extension/tables/`.
Files without `_all` cover conversations 5-9, which were not used for tuning: these are the main result.

#### EverMemBench

```bash
# 1. Data
.venv/bin/hf download EverMind-AI/EverMemBench-Dynamic --repo-type dataset --include "0[1-5]/*" --local-dir data/evermembench/download
for p in 01 02 03 04 05; do
    cp data/evermembench/download/$p/dialogue.json data/evermembench/dialogue_$p.json
    cp data/evermembench/download/$p/qa_$p.json data/evermembench/qa_$p.json
done

# 2. Run: Llama-3.2-3B, then Llama-3.2-1B, on the first 2,500 messages of each project
extension/evermem/run.sh
MODEL=meta-llama/Llama-3.2-1B-Instruct TAG=llama3.2-1b extension/evermem/run.sh

# 3. Tables (results/extension/tables/evermem_<run>.csv) and figures (plots/evermem/)
for run in llama3.2-3b_n2500 llama3.2-1b_n2500; do
    .venv/bin/python -m extension.evermem.score $run
    .venv/bin/python plots/evermem/plot_evermem.py $run
done
```

### Extension 2: Adaptive-k

Compares the original search (k=10), Adaptive-k, and Adaptive-k with a buffer of 5 notes that ignores the lowest 10%.
All three answer from the same memories.

```bash
extension/adaptive_k/run.sh                     # Qwen2.5-1.5B, then Llama-3.2-1B
MODELS="qwen2.5-1.5b" extension/adaptive_k/run.sh
```

It reuses the memories of `extension/locomo/run_all.sh` if all 10 exist, and otherwise builds its own.
Output: `results/extension/adaptive_k/`.

Reported result for Qwen2.5-1.5B on all 1,986 questions
(`results/extension/tables/adaptive_k_qwen2.5-1.5b_overall.csv`, and `_by_category.csv`):

| Search | F1 | BLEU-1 | Notes (average) | Prompt tokens | Seconds per question |
|---|---|---|---|---|---|
| Original A-Mem, k=10 | 26.05 | 21.03 | 10.0 | 2,930 | 1.29 |
| Adaptive-k | 24.66 | 20.17 | 124.9 | 3,347 | 4.39 |
| Adaptive-k, buffer 5, top 90% | 26.07 | 21.11 | 7.6 | 2,237 | 1.20 |

With the buffer, F1 stays the same with 24% fewer prompt tokens. Only these tables are in git, not the predictions.
Llama-3.2-1B was not finished. The Advers score here uses the authors' default reference ("Not mentioned in the
conversation"), so it cannot be compared with our Table 1.

### Other figures and checks

| Result | Command | Needs |
|---|---|---|
| Advers under both scoring rules | `.venv/bin/python plots/locomo/reproduction/advers_protocol/plot_advers_protocol.py` | predictions |
| Bootstrap intervals for Table 1 | `.venv/bin/python plots/locomo/reproduction/bootstrap/plot_bootstrap.py` | predictions |
| t-SNE of the notes (paper Figure 4) | `.venv/bin/python plots/locomo/reproduction/tsne/plot_tsne.py` | memories of Table 3, rounds 2 and 3 |

## Reading the results

- **New runs will not give identical numbers.** Answers are sampled at temperature 0.7 and the memories are generated too.
- **Advers** in our Tables 1, 3, 5 and 6 is scored against the trap answer, as in the paper: higher means misled more often.
- **Check for empty answers.** A failed model call is saved as an empty answer and scored as wrong. The count is under
  `llm_failures` in each LoCoMo result file.
- The memories are not in git (`a_mem/cached_memories_*/`), so a fresh clone must rebuild them for new answers.

## Options

These work with most run scripts: `GPU=1` (which GPU), `PORT=30010` (if 30000 is in use; `PORT_A` for `run_all_experiments.sh`).
Logs are in `logs/`.

## Layout

| Path | Contents |
|---|---|
| `a_mem/` | Authors' code, unmodified (source and commit in `a_mem/UPSTREAM.md`) |
| `experiments/reproduction/table*/` | Run scripts of the reproduction, one folder per table |
| `experiments/configs/` | Settings of each run |
| `analysis/reproduction/` | Scoring: our numbers next to the paper's |
| `extension/method/`, `extension/locomo/`, `extension/evermem/` | Graph retrieval: the method and its two benchmarks |
| `extension/adaptive_k/` | Adaptive-k |
| `results/reproduction/`, `results/extension/` | Predictions (`raw/`, `evermem/`) and tables (`tables/`) |
| `plots/` | Figures and the scripts that draw them |
| `report/` | LaTeX source and figures |
| `docs/` | Paper notes and analyses |
| `baselines/full_context.py` | Full-context baseline, not implemented |
