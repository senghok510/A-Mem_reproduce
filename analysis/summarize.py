"""Print F1 / BLEU-1 (x100) per LoCoMo category for one or more result files.

Usage:
    python analysis/summarize.py results/raw/amem_gpt-4o-mini_k*.json
"""

import json
import sys

CATEGORIES = {1: "MultiHop", 2: "Temporal", 3: "OpenDom", 4: "SingleHop", 5: "Advers"}


def main(paths: list[str]) -> None:
    header = f"{'file':<40}" + "".join(f"{name:>20}" for name in CATEGORIES.values())
    print(header)
    print(f"{'':<40}" + "".join(f"{'F1':>10}{'BLEU-1':>10}" for _ in CATEGORIES))
    for path in paths:
        metrics = json.load(open(path))["aggregate_metrics"]
        row = f"{path.split('/')[-1]:<40}"
        for cat in CATEGORIES:
            m = metrics.get(f"category_{cat}", {})
            f1 = m.get("f1", {}).get("mean", float("nan")) * 100
            bleu = m.get("bleu1", {}).get("mean", float("nan")) * 100
            row += f"{f1:>10.2f}{bleu:>10.2f}"
        print(row)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
