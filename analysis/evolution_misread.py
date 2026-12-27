"""How often does A-Mem misread the model's evolution decision?

Rebuilds evolution-decision prompts from the finished full A-Mem memories, sends them with upstream's
own client, and parses the replies with upstream's own parser. a_mem/ is used but not modified.

The prompts are close to the original ones, not identical: the memories are the final ones, so some
notes were rewritten after the original decision was made.

Each reply gets one group:
    exact        the DECISION field is exactly one of the four options: no guessing needed
    misread_no   the reply names NO_EVOLUTION and no other option, but was parsed as an action
    fallback_ok  not exact, but the reply names one single option and the parser returned it
    unclear      not exact, anything else: must be read by a person

Writes every reply to a JSON file, so the groups can be checked by hand.
Started by experiments/run_evolution_misread.sh, which also starts vLLM.
"""

import argparse
import json
import pickle
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "a_mem"))
import llm_text_parsers as lp  # noqa: E402
import memory_layer_robust as ml  # noqa: E402

OPTIONS = ("NO_EVOLUTION", "STRENGTHEN_AND_UPDATE", "UPDATE_NEIGHBOR", "STRENGTHEN")


def options_named(reply):
    """The option names written in the reply. Exact names only: plain 'strengthen' in a sentence does not count."""
    text = re.sub(r"NO EVOLUTION", "NO_EVOLUTION", reply)
    return set(re.findall(r"\b(" + "|".join(OPTIONS) + r")\b", text))


def classify(reply):
    parsed = lp.parse_evolution_decision(reply)["decision"]
    field = lp._extract_section(reply, "DECISION", ["REASON"]).strip().upper().replace(" ", "_")
    named = options_named(reply)
    if field in OPTIONS and field == parsed:
        group = "exact"
    elif named == {"NO_EVOLUTION"} and parsed != "NO_EVOLUTION":
        group = "misread_no"
    elif named == {parsed}:
        group = "fallback_ok"
    else:
        group = "unclear"
    return parsed, group


def build_prompts(cache, per_conv, encoder):
    prompts = []
    for conv in range(10):
        with open(cache / f"memory_cache_sample_{conv}.pkl", "rb") as f:
            notes = list(pickle.load(f).values())
        emb = np.load(cache / f"retriever_cache_embeddings_sample_{conv}.npy")
        assert len(emb) == len(notes), f"conversation {conv}: {len(emb)} embeddings, {len(notes)} notes"
        emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        # the first note has no neighbours, so upstream makes no decision for it
        for i in np.unique(np.linspace(1, len(notes) - 1, per_conv).astype(int)):
            note = notes[i]
            sims = emb[:i] @ encoder.encode([note.content])[0]
            memory_str = "".join(  # as in find_related_memories
                f"memory index:{j}\t talk start time:{notes[j].timestamp}\t memory content: {notes[j].content}"
                f"\t memory context: {notes[j].context}\t memory keywords: {notes[j].keywords}"
                f"\t memory tags: {notes[j].tags}\n" for j in np.argsort(sims)[-5:][::-1])
            prompts.append((conv, int(i), lp.EVOLUTION_DECISION_PROMPT.format(
                context=note.context, content=note.content, keywords=note.keywords,
                nearest_neighbors_memories=memory_str)))
    return prompts


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", type=Path, required=True, help="folder with memory_cache_sample_*.pkl")
    p.add_argument("--model", required=True)
    p.add_argument("--port", type=int, default=30000)
    p.add_argument("--per_conv", type=int, default=100, help="decisions per conversation")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    from sentence_transformers import SentenceTransformer
    prompts = build_prompts(args.cache, args.per_conv, SentenceTransformer("all-MiniLM-L6-v2"))
    print(f"{len(prompts)} prompts built", flush=True)
    llm = ml.RobustVLLMController(args.model, vllm_port=args.port)

    def ask(item):
        conv, i, prompt = item
        try:
            reply = llm.get_completion(prompt) or ""
        except Exception as e:  # counted, never hidden
            return {"conv": conv, "note": i, "group": "failed", "error": str(e)}
        if not reply.strip():
            return {"conv": conv, "note": i, "group": "empty"}
        parsed, group = classify(reply)
        return {"conv": conv, "note": i, "group": group, "parsed": parsed, "reply": reply}

    with ThreadPoolExecutor(16) as pool:
        rows = list(pool.map(ask, prompts))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"model": args.model, "cache": args.cache.name, "rows": rows}, indent=1))

    for name in ("group", "parsed"):
        print(f"\n{name}")
        for key, n in Counter(r.get(name, "-") for r in rows).most_common():
            print(f"  {key:22} {n:5}  {100 * n / len(rows):5.1f}%")
    print(f"\nreplies: {args.output}")


if __name__ == "__main__":
    main()
