"""One LoCoMo conversation with one of the versions listed in experiments/configs/graph_retrieval.yaml.

Sets the search of that version, then runs the same evaluation as the reproduction
(experiments/reproduction/table3/ablation_eval.py, full A-Mem). With the same --work_dir, all versions
answer from the same memories. Run "original" first: it builds them, the others load them.

k and the search settings come from the config file; all other options are ablation_eval.py's.

Usage, with a vLLM server running:
    python -m extension.locomo.run_eval --version graph_tuned --model meta-llama/Llama-3.2-1B-Instruct \\
        --conv 0 --port 30000 --work_dir <memories> --output <result.json>
"""

import argparse
import runpy
import sys
from pathlib import Path

import yaml

from extension.common import ROOT
from extension.method.answer_prompt import use_prompt
from extension.method.graph_retrieval import use_retrieval

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
parser.add_argument("--version", default="original")
parser.add_argument("--config", type=Path, default=ROOT / "experiments" / "configs" / "graph_retrieval.yaml")
args, rest = parser.parse_known_args()

versions = yaml.safe_load(args.config.read_text())["versions"]
if args.version not in versions:
    parser.error(f"unknown version {args.version}; the config has {', '.join(versions)}")
settings = dict(versions[args.version])
k, prompt = settings.pop("k"), settings.pop("prompt", [])
use_retrieval(settings.pop("retrieval"), **settings)
use_prompt(prompt)
print(f"version: {args.version} {versions[args.version]}", flush=True)

script = ROOT / "experiments" / "reproduction" / "table3" / "ablation_eval.py"
sys.argv = [str(script), "--variant", "full", "--k", str(k), *rest]
runpy.run_path(str(script), run_name="__main__")
