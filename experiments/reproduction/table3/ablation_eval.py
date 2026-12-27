"""One conversation of the A-Mem ablation (paper Table 3), using a_mem/ without editing it.

Variants:
    full       complete A-Mem, nothing removed
    no_lg_me   no link generation, no memory evolution: notes are stored as first analysed
    no_me      link generation only: neighbours' notes are never rewritten

Runs upstream's own evaluate_dataset on a single conversation, so that conversations can run in
parallel. The conversation keeps its original index, so the two Advers options appear in the same
order as in the full A-Mem run. Called by run_ablation.sh.

Patched in memory only: the ablated step, the folder for caches and logs (never full A-Mem's), and
BERTScore, which keeps its model loaded instead of reloading it for every question.
"""

import argparse
import builtins
import os
import sys
from pathlib import Path

AMEM = Path(__file__).resolve().parents[3] / "a_mem"

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--variant", choices=("full", "no_lg_me", "no_me"), required=True)
parser.add_argument("--model", required=True)
parser.add_argument("--conv", type=int, required=True, help="conversation index, 0-9")
parser.add_argument("--k", type=int, required=True)
parser.add_argument("--port", type=int, required=True)
parser.add_argument("--work_dir", type=Path, required=True, help="where memory caches and logs go")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--categories", type=int, nargs="+", choices=(1, 2, 3, 4), help="answer only these; default: all five")
args = parser.parse_args()

sys.path.insert(0, str(AMEM))
import memory_layer_robust as ml  # noqa: E402
import test_advanced_robust as t  # noqa: E402
import utils  # noqa: E402
from bert_score import BERTScorer  # noqa: E402

# --- the ablation ---
if args.variant == "no_lg_me":
    ml.RobustAgenticMemorySystem.process_memory = lambda self, note: (False, note)
elif args.variant == "no_me":
    parse = ml.parse_evolution_decision
    LINKS_ONLY = {"STRENGTHEN_AND_UPDATE": "STRENGTHEN", "UPDATE_NEIGHBOR": "NO_EVOLUTION"}

    def without_updates(response):
        result = parse(response)
        return {**result, "decision": LINKS_ONLY.get(result["decision"], result["decision"])}

    ml.parse_evolution_decision = without_updates

# --- one conversation, under its original index ---
only = [t.load_locomo_dataset(AMEM / "data" / "locomo10.json")[args.conv]]
if args.categories:  # Advers cannot be selected: its option order depends on the question's position in the full list
    only[0].qa = [q for q in only[0].qa if int(q.category) in args.categories]
t.load_locomo_dataset = lambda _path: only
t.enumerate = lambda it: builtins.enumerate(it, args.conv if it is only else 0)

# --- caches and logs: evaluate_dataset puts them next to its own file ---
args.work_dir.mkdir(parents=True, exist_ok=True)
t.__file__ = str(args.work_dir / "test_advanced_robust.py")

scorer = BERTScorer(lang="en")
utils.bert_score = lambda cands, refs, lang, verbose: scorer.score(cands, refs)

# --- progress line every 25 notes; upstream logs nothing while building memory ---
turns = sum(len(s.turns) for s in only[0].conversation.sessions.values())
add, built = t.RobustAdvancedMemAgent.add_memory, 0


def add_with_progress(self, *a, **kw):
    global built
    add(self, *a, **kw)
    built += 1
    if built % 25 == 0 or built == turns:
        print(f"PROGRESS conversation {args.conv}: {built}/{turns} notes", flush=True)


t.RobustAdvancedMemAgent.add_memory = add_with_progress

# Write under a temp name, so an interrupted run never looks finished.
tmp = args.output.with_suffix(".tmp")
t.evaluate_dataset(str(AMEM / "data" / "locomo10.json"), args.model, str(tmp), backend="vllm",
                   retrieve_k=args.k, sglang_port=args.port, seed=42)
os.replace(tmp, args.output)
