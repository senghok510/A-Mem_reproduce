"""Answer the EverMemBench questions of one project with several search versions, all from the same memory.

The versions come from experiments/configs/graph_retrieval.yaml, with the settings tuned on LoCoMo. A-Mem's search keywords
are generated once per question and shared by all versions. Prompts are the benchmark's own (eval/config/prompts.yaml), with
temperature 0. Multiple choice is scored by the chosen letter. Written answers are scored with F1 and the other
LoCoMo metrics instead of the official GPT judge, so those scores cannot be compared with the paper's.

Usage: python -m extension.evermem.answer --memory project_01_n2500.pkl --project 01 --limit 2500 --model <model> \
           --port 30000 --versions original graph_tuned no_graph --output_dir <folder>
"""

import argparse
import json
import os
import pickle
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from extension.common import VERSIONS
from extension.evermem.data import load
from extension.method.graph_retrieval import format_notes, shown_notes
from llm_text_parsers import parse_keywords_response  # noqa: E402
from memory_layer_robust import SimpleEmbeddingRetriever  # noqa: E402

CHOICE = """You are a rigorous question-answering assistant. You will be given retrieved memories from
a multi-person group chat and one multiple-choice question with four options.
Your task is to choose the single best answer (A/B/C/D) based ONLY on the provided memories.

Rules:
1. Use only information explicitly stated in the memories or directly entailed by them.
   Do NOT use outside knowledge, assumptions, or guesses beyond the memories.
2. The memories come from group chat conversations involving multiple participants.
   Pay attention to who said what and when.
3. If multiple options seem plausible, choose the one most strongly and directly supported
   by the memories.
4. If the memories do not provide enough information to be certain, you MUST still pick one
   option (A/B/C/D). Choose the option that is least inconsistent with the memories.
5. Pay special attention to timestamps to determine when events occurred.
6. If memories contain contradictory information, prioritize the most recent memory.
7. Do NOT output any reasoning, explanation, punctuation, or extra text.

Output format (must be followed exactly):
Output ONLY a single uppercase letter: A or B or C or D

[MEMORIES]
{context}

[QUESTION]
{question}

[OPTIONS]
{options}
"""
OPEN = """You are an intelligent memory assistant tasked with retrieving accurate information from conversation memories. You will be given retrieved memories from a multi-person group chat and one open-ended question.
Your task is to answer the question using ONLY the information in the memories.

# INSTRUCTIONS:
1. Carefully analyze all provided memories from the group chat.
2. Pay special attention to timestamps to determine when events occurred.
3. If the question asks about a specific event or fact, look for direct evidence in the memories.
4. If memories contain contradictory information, prioritize the most recent memory.
5. If the question involves time references (like "last year", "two months ago"), calculate the actual date based on the memory's timestamp.
6. Always convert relative time references to specific dates, months, or years in your answer.
7. Pay attention to who said what - the memories may involve multiple participants.
8. The answer should be concise and specific (under 5-6 words when possible).
9. Do NOT output any reasoning steps, explanations, or extra text beyond the final answer.

# APPROACH (Think step by step internally):
1. Examine all memories that contain information related to the question.
2. Examine timestamps and content carefully.
3. Look for explicit mentions of dates, times, locations, or events that answer the question.
4. If the answer requires calculation (e.g., converting relative time references), do so.
5. Formulate a precise, concise answer based solely on the evidence in the memories.

Output format (must be followed exactly):
Output ONLY the answer text

[MEMORIES]
{context}

[QUESTION]
{question}
"""
KEYWORDS = "Given the following question, generate several keywords separated by commas.\n\nQuestion: {}\n\nKeywords:"


def letter(text: str) -> str:
    found = re.search(r"\b([ABCD])\b", text)
    return found[1] if found else ""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--memory", type=Path, required=True)
    p.add_argument("--project", required=True)
    p.add_argument("--limit", type=int, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--port", type=int, default=30000)
    p.add_argument("--versions", nargs="+", required=True)
    p.add_argument("--output_dir", type=Path, required=True)
    a = p.parse_args()

    def ask(prompt: str, temperature: float) -> tuple[str, int]:
        r = requests.post(f"http://localhost:{a.port}/v1/chat/completions", timeout=300, json={
            "model": a.model, "temperature": temperature, "max_tokens": 1000, "seed": 42,
            "messages": [{"role": "system", "content": "Follow the format specified in the prompt exactly. Do not add extra commentary."},
                         {"role": "user", "content": prompt}]})
        r.raise_for_status()
        d = r.json()
        return d["choices"][0]["message"]["content"] or "", d["usage"]["prompt_tokens"]

    state = pickle.loads(a.memory.read_bytes())
    notes = list(state["memories"].values())
    retriever = SimpleEmbeddingRetriever()
    retriever.corpus, retriever.embeddings, retriever.document_ids = state["corpus"], state["embeddings"], state["document_ids"]
    _, questions = load(a.project, a.limit)
    assert len(notes) == a.limit, f"{len(notes)} notes, expected {a.limit}"
    a.output_dir.mkdir(parents=True, exist_ok=True)

    saved = a.output_dir / f"keywords_{a.project}.json"
    if saved.exists():
        keywords = json.loads(saved.read_text())
    else:
        with ThreadPoolExecutor(4) as pool:
            replies = pool.map(lambda q: ask(KEYWORDS.format(q["question"]), 0)[0], questions)
            keywords = {q["id"]: parse_keywords_response(r) for q, r in zip(questions, replies)}
        saved.write_text(json.dumps(keywords, indent=1, ensure_ascii=False))

    for version in a.versions:
        out = a.output_dir / f"{version}_{a.project}.json"
        if out.exists():
            continue

        def prepare(q):
            shown = shown_notes(VERSIONS[version], q["question"], keywords[q["id"]], notes, retriever)
            context = format_notes([notes[i] for i in shown])
            options = "\n".join(f"{k}. {re.sub(rf'^{k}[.:] *', '', str(v))}" for k, v in (q["options"] or {}).items())
            return shown, (CHOICE if options else OPEN).format(context=context, question=q["question"], options=options)

        prepared = [prepare(q) for q in questions]
        with ThreadPoolExecutor(4) as pool:
            replies = list(pool.map(lambda x: ask(x[1], 0), prepared))
        rows = []
        for q, (shown, _), (reply, tokens) in zip(questions, prepared, replies):
            row = {**q, "prediction": reply.strip(), "tokens": tokens, "shown": shown,
                   "recall": len(set(shown) & set(q["evidence"])) / len(q["evidence"]),
                   "hit": bool(set(shown) & set(q["evidence"]))}
            if q["options"]:
                row["correct"] = letter(row["prediction"]) == q["answer"].strip()
            rows.append(row)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps({"model": a.model, "version": version, "settings": VERSIONS[version], "project": a.project,
                                   "limit": a.limit, "build_failures": state["failures"], "results": rows},
                                  indent=1, ensure_ascii=False))
        os.replace(tmp, out)
        print(f"PROGRESS {version} project {a.project}: {len(rows)} questions", flush=True)


if __name__ == "__main__":
    main()
