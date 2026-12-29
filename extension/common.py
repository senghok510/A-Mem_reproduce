"""Paths, settings and small helpers shared by the LoCoMo and EverMemBench scripts."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/extension"
RAW, TABLES = RESULTS / "raw", RESULTS / "tables"
for folder in ("a_mem", "analysis/reproduction"):  # the authors' code and the reproduction's own scoring
    if str(ROOT / folder) not in sys.path:
        sys.path.insert(0, str(ROOT / folder))

CONFIG = yaml.safe_load((ROOT / "experiments/configs/graph_retrieval.yaml").read_text())
VERSIONS = CONFIG["versions"]            # name -> search settings
TUNED_ON, HELD_OUT = CONFIG["tuning"]["used_for_tuning"], CONFIG["tuning"]["held_out"]  # LoCoMo conversations
SPLITS = {"held_out": (HELD_OUT, ""), "all": (sorted(HELD_OUT + TUNED_ON), "_all")}     # name -> (conversations, file suffix)


def margin95(d: np.ndarray) -> float:
    """95% margin of a mean of paired differences, for the choice of questions (not for run-to-run variation)."""
    return 1.96 * d.std(ddof=1) / len(d) ** 0.5


def result_file(tag: str, version: str, conv: int) -> Path:
    return RAW / f"{tag}_{version}/conv_{conv}.json"


def load_result(tag: str, version: str, conv: int) -> dict:
    return json.loads(result_file(tag, version, conv).read_text())


def write_csv(path: Path, rows: list) -> None:
    """rows: lists (the first is the header) or dictionaries (their keys, in order of appearance, are the header)."""
    if isinstance(rows[0], dict):
        fields = list(dict.fromkeys(k for r in rows for k in r))
        rows = [fields] + [[r.get(k, "") for k in fields] for r in rows]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        csv.writer(f).writerows(rows)
    print(f"Wrote {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
