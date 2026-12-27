"""Joins the ten per-conversation results of a parallel run into one file, in the format of a normal run.

The averages are computed by upstream's own aggregate_metrics over all questions.
Usage: python analysis/reproduction/merge_conversations.py <folder with conv_N.json> <output.json>
"""

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
N_CONVS = 10


def merge(parts: list[dict]) -> dict:
    sys.path.insert(0, str(ROOT / "a_mem"))
    from utils import aggregate_metrics

    results = [r for p in parts for r in p["individual_results"]]
    failures = Counter()
    for p in parts:
        failures.update(p["llm_failures"])
    counts = Counter(str(r["category"]) for r in results)
    return {**parts[0], "total_questions": len(results), "category_distribution": dict(counts),
            "aggregate_metrics": aggregate_metrics([r["metrics"] for r in results], [r["category"] for r in results]),
            "cached_samples": sorted(c for p in parts for c in p["cached_samples"]),
            "stale_cache_samples": sorted(c for p in parts for c in p["stale_cache_samples"]),
            "llm_failures": dict(failures), "individual_results": results}


if __name__ == "__main__":
    folder, out = Path(sys.argv[1]), Path(sys.argv[2])
    files = [folder / f"conv_{c}.json" for c in range(N_CONVS)]
    if missing := [f.name for f in files if not f.exists()]:
        sys.exit(f"ERROR: not merged, missing in {folder}: {missing}")
    merged = merge([json.loads(f.read_text()) for f in files])
    out.write_text(json.dumps(merged, indent=2))
    print(f"Wrote {out}: {merged['total_questions']} questions, failures: {merged['llm_failures'] or 'none'}")
