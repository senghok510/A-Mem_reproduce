"""Joins the Adaptive-k tables of all finished models. No model is run.

Usage: python -m extension.adaptive_k.compare_models [--results results/extension/adaptive_k] [--ratio 1.0]
Writes cross_model_overall.csv and cross_model_by_category.csv in the results folder.
"""

import argparse
from pathlib import Path

from extension.adaptive_k.adaptive_k import save_cross_model_comparison

ROOT = Path(__file__).resolve().parents[2]
TAGS = ["qwen2.5-1.5b", "llama3.2-1b"]

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=ROOT / "results" / "extension" / "adaptive_k")
    p.add_argument("--ratio", default="1.0")
    a = p.parse_args()
    for path in save_cross_model_comparison({t: a.results / f"{t}_r{a.ratio}" for t in TAGS}, a.results).values():
        print(f"\n{path}\n{path.read_text()}")
