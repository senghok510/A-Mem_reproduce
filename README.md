# A-Mem: reproduction and extension

Reproduction of *A-Mem: Agentic Memory for LLM Agents* (Xu et al., 2025,
[arXiv:2502.12110](https://arxiv.org/abs/2502.12110)) on LoCoMo, plus an extension.

## Layout

| Path | Contents |
|---|---|
| `a_mem/` | Authors' code, unmodified (source and commit in `a_mem/UPSTREAM.md`) |
| `baselines/full_context.py` | Full-context ("LoCoMo") baseline |
| `experiments/configs/` | One config per run: model, k, seed |
| `experiments/run_*.sh` | Scripts that run the configs |
| `experiments/reproduction/` | Faithful reproduction runs (paper protocol, authors' code unchanged) |
| `extension/` | Extension code |
| `results/raw/` | Every prediction file (JSON) |
| `results/tables/` | CSVs used in the report |
| `results/reproduction/{raw,tables}/` | Reproduction predictions and Table 1 CSV |
| `analysis/` | Notebooks and scripts that make figures |
| `analysis/reproduction/` | Table 1 comparison against the paper |
| `plots/locomo/reproduction/` | LoCoMo figures, ours vs paper (one folder per table) |
| `plots/locomo/extension/` | LoCoMo figures, our method vs A-Mem: `table1/`, `table5/`, `table6/` scores, `table3/` ablation |
| `plots/evermem/` | EverMemBench figures, our method vs A-Mem: `table1/` scores, `table3/` what the graph adds |
| `report/` | LaTeX source and PDF |
| `docs/` | Paper notes |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing each table

TODO: one command per table, e.g.

| Table | Command | Output |
|---|---|---|
| Paper Table 1 | `experiments/run_table1.sh` | `results/tables/table1.csv` |
