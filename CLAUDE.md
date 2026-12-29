# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

A reproduction of *A-Mem: Agentic Memory for LLM Agents* ([arXiv:2502.12110](https://arxiv.org/abs/2502.12110))
on the LoCoMo-10 benchmark, plus an extension. The target is the paper's Table 1 (F1 / BLEU-1 per
question category).

**`a_mem/` is the authors' upstream code and must not be edited.** `a_mem/UPSTREAM.md` pins it to
`WujiangXu/AgenticMemory@f9a173d`; it was verified byte-identical to that commit on 2026-12-09 (only
generated caches, logs and `__pycache__` differ). Keeping it pristine is what makes the numbers
comparable to the paper. Put changes in `extension/` or `baselines/`, and harness changes in
`experiments/`.

**Faithful-reproduction work lives in `reproduction/` subfolders:** `experiments/reproduction/`,
`analysis/reproduction/`, `results/reproduction/{raw,tables}/`, `plots/locomo/reproduction/`. These follow the
paper's protocol with no changes or improvements. Anything beyond that (side analyses such as
`plots/locomo/reproduction/advers_protocol/`, baselines, the extension) goes outside those subfolders.

`baselines/full_context.py` and `experiments/run_example.sh` are stubs (`NotImplementedError` / TODO).
The extension (graph retrieval, LoCoMo and EverMemBench runs) is described in `extension/README.md`. The README's "Reproducing each table" table is also still a TODO.

## Environment

The README's `python -m venv` instructions do not work here. The system Python 3.12 lacks dev headers,
and vLLM's Triton JIT shells out to gcc during KV-cache profiling, failing with
`Python.h: No such file or directory`. Use uv's managed Python, which ships headers:

```bash
uv python install 3.12
uv venv --managed-python --python 3.12 .venv
uv pip install -r requirements.txt
```

`requirements.txt` pins `vllm==0.34.0`. Three pins were adjusted to let it resolve (`torch==2.14.0`,
`filelock>=4.2.4`, `pillow>=13.0.0`) — loosening them makes uv backtrack to a 2023 vLLM with no wheels
and attempt a CUDA source build.

Credentials go in `.env`: `OPENAI_API_KEY` for the GPT runs, `HF_TOKEN` for the
gated `meta-llama/Llama-3.2-*` weights (accept Meta's licence on HF first, or startup dies with
`GatedRepoError: 401`). The run scripts source `.env` themselves.

## Commands

```bash
# Full Table 1 sweep: 4 local models via vLLM, one GPU, serial. Resumable.
experiments/reproduction/run_all_experiments.sh
RUN_OPENAI=0 experiments/reproduction/run_all_experiments.sh   # skip GPT rows
RUN_LOCAL=0  experiments/reproduction/run_all_experiments.sh   # GPT rows only
PAIR=1       experiments/reproduction/run_all_experiments.sh   # two vLLM servers share the GPU
GPU=1 PORT_A=30010 experiments/reproduction/run_all_experiments.sh

# One evaluation, by hand (what the script invokes per model/k)
cd a_mem && python test_advanced_robust.py \
    --backend vllm --model meta-llama/Llama-3.2-1B-Instruct \
    --dataset data/locomo10.json --output ../results/reproduction/raw/amem_llama3.2-1b_k10.json \
    --retrieve_k 10 --seed 42 --sglang_port 30000

# API-backed sweep over k (no vLLM server; still loads the embedding model locally)
MODEL=gpt-4o-mini KS="10 50" experiments/reproduction/run_amem.sh

# Analysis
python analysis/reproduction/table1.py                              # ours vs paper, writes results/reproduction/tables/table1_amem.csv
python analysis/summarize.py results/reproduction/raw/amem_*_k*.json  # F1/BLEU-1 per category, one row per file
```

There is **no test suite** — no `def test_` exists anywhere. Do not run bare `pytest`: it collects
`a_mem/test_advanced.py` and `a_mem/test_advanced_robust.py` by name, but those are CLI evaluation
scripts, not tests.

Quick progress check on a long run (memory construction logs nothing per turn, so silence is normal):

```bash
ls a_mem/cached_memories_robust_*/*/memory_cache_sample_*.pkl   # one per finished sample
grep -a "No cached memories found for sample" logs/amem_*.log | tail -1
curl -s localhost:30000/metrics | grep -a request_success_total
```

## Architecture

### Two phases per sample, interleaved in one loop

`evaluate_dataset` in `a_mem/test_advanced_robust.py` loops over the 10 LoCoMo conversations. Per
iteration it calls `load_or_build(sample_idx)` (builds or loads that conversation's memory) **before**
logging `Processing sample N/10`, then answers that sample's questions. Two consequences when reading
logs: the `Processing sample N/10` line is 1-indexed and fires *after* the build, whereas
`No cached memories found for sample N` is 0-indexed and is the reliable progress marker.

Memory construction dominates: ~86% of wall time. A full `llama3.2-1b` k=10 run took **~17.75 h** on
one A2 16 GB (~11 s/turn over 5,882 turns, ~3.3 s/question over 1,986 questions, ~1,100 tokens/call).
All four local models serially is roughly 6 days. Samples are independent, so sample-level parallelism
is the main available speed-up.

### Duplicated code paths — know which one runs

| JSON-schema version | Plain-text version (**the one used**) |
|---|---|
| `memory_layer.py` | `memory_layer_robust.py` |
| `test_advanced.py` | `test_advanced_robust.py` |

The `*_robust` pair drops structured-output dependence and parses prose with
`llm_text_parsers.py`, falling back to regex section extraction and then heuristics. Both run scripts
call the robust pair. `RobustAdvancedMemAgent.retrieve_memory_llm` is dead code — nothing calls it.

### Memory build

`RobustAgenticMemorySystem.add_note` → `RobustMemoryNote.analyze_content` (LLM extracts keywords,
context, tags) → `process_memory` retrieves neighbours and asks for an `EVOLUTION_DECISION`, which may
`STRENGTHEN` (link notes) or `UPDATE_NEIGHBOR` (rewrite a neighbour's context/tags). About 3.6–3.9 LLM
calls per conversation turn.

Retrieval is `SimpleEmbeddingRetriever` (`all-MiniLM-L6-v2`, cosine similarity). Neighbour embeddings
go **stale by design** after an update: the index is only rebuilt by `consolidate_memories()`, called
every `evo_threshold=100` evolutions. `--refresh_index` re-embeds immediately instead, which departs
from paper behaviour and writes to a separate cache directory.

### Backends

`RobustLLMController` is a factory over `openai | ollama | sglang | vllm`. Note that **`--sglang_port`
is also the vLLM port** — there is no `--vllm_port`. The request payload
(`memory_layer_robust.py:189`) carries only `model`, `messages`, `temperature`, `max_tokens`.

### Caching

Cache directory name is `cached_memories_robust_{backend}_{model}{_refresh}`. Two implications:

- The model name's `/` creates a nested path, e.g.
  `a_mem/cached_memories_robust_vllm_meta-llama/Llama-3.2-1B-Instruct/`.
- **`k` is not in the name**, so a k-sweep over one model reuses its memories and only re-runs QA —
  which is why the second k value is far cheaper than the first.

Each `.pkl` gets a `.version` stamp; `cache_is_current` flags caches written by a different memory-layer
version into `stale_cache_samples` in the result JSON rather than rebuilding them.

### Scoring and aggregation

`utils.calculate_metrics` computes exact-match, token-set F1, ROUGE, BLEU-1..4, BERTScore, METEOR and
SBERT similarity per question; `aggregate_metrics` reports mean/std/median/min/max per category and
overall. There is no LLM judge. Category 5 additionally gets `adversarial_correct` via
`is_not_mentioned`. Results are written **once, at the end** of a run — a killed run loses its
predictions but keeps its memory caches.

LoCoMo categories: 1 MultiHop (282 q), 2 Temporal (321), 3 OpenDom (96), 4 SingleHop (841),
5 Adversarial (446); 1,986 total.

## Gotchas that have already cost time

- **Runs are not reproducible.** Every call uses `temperature=0.7` and sends no per-request `seed`.
  `--seed 42` only shuffles the order of the two category-5 answer options. vLLM's engine seed defaults
  to 0, so sampling draws from a shared global RNG whose state advances per token — deterministic only
  if an identical request sequence is replayed against a fresh server, which cache reuse and per-model
  server restarts prevent. Report a spread from repeated runs, not a single run's numbers.
- **The Advers column is not comparable to the paper by default.** `legacy_c5_reference` defaults to
  `False`, scoring category 5 against `"Not mentioned in the conversation"`. The paper scored against
  the *adversarial* answer, so a correctly-refusing model scores near 0 there. This is upstream's own
  default and its docstring says so. **This reproduction follows the paper's protocol:**
  `analysis/reproduction/table1.py` scores Advers against the adversarial answer, rescoring runs made without
  `--legacy_c5_reference` from their stored predictions (the flag changes only the reference string,
  not the prompt or prediction, so this equals re-running with it). The raw `aggregate_metrics`
  category 5 in those JSONs is still upstream's default, so don't read Advers from them directly.
- **`analysis/reproduction/table1.py` does not average over k.** `PAPER_K` selects a different k per category from
  the paper's Table 8 (e.g. `llama3.2-3b` is `[10, 20, 10, 10, 10]`, so k=20 supplies only Temporal).
  `ours()` returns `None` if any required `amem_<model>_k<k>.json` is missing, so a model is skipped
  silently until every k in its row exists.
- **Failures are absorbed, not raised.** Empty completions, unparseable evolution decisions and bad
  link indices increment counters surfaced as `llm_failures` in the result JSON. Check it — a run with
  many failures otherwise reads as a clean low score. `max_tokens=1000` truncations (vLLM
  `finished_reason="length"`) are likewise silent.
- **vLLM 0.34 is V1-only.** `VLLM_USE_V1` and the XFORMERS attention backend were removed, so
  `experiments/reproduction/run_all_experiments.sh` cannot be a copy of `a_mem/run_all_experiments.sh`, which sets
  both. That script also hardcodes the authors' 8-GPU cluster paths; the `experiments/` version
  parameterises paths/GPU/ports, uses one `.venv` for both A-Mem and vLLM, and waits for the GPU to
  release memory between models (vLLM's profiler aborts if free memory grows mid-measurement).
- **Two log destinations.** `a_mem/logs/eval_robust_*.log` is written by `evaluate_dataset` itself;
  `logs/amem_<tag>_k<k>.log` is the harness capturing stdout. The latter grows to tens of MB — it logs
  every retrieved context.

## Reference

`docs/experiment-flow.md` — end-to-end mermaid diagrams (orchestration, module map, data model, memory
build, evolution step, QA, scoring) with an LLM call budget. `docs/A-mem.md` — paper notes.



# once, with Claude Code not running:
cp -a ~/.claude /home/onyxia/work/.claude
ln -s /home/onyxia/work/.claude ~/.claude

# at the start of every new Onyxia session (the symlink dies with the container):
ln -sfn /home/onyxia/work/.claude ~/.claude