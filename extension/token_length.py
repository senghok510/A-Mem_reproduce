"""Token length of the prompts that answer the questions (the paper's "Token Length" column in Table 1).

Counts the whole answer prompt (retrieved notes + instructions + question) with the model's own tokenizer. Not counted:
the short call that generates the search keywords (the same for every version), the chat template and the answer.
The prompts are read from logs/extension/. The counts are kept in results/extension/tokens_<tag>.json, so the
logs are needed only once.
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROMPT = re.compile(r"^INFO:locomo_eval_robust:User Prompt: (.*?)(?=^\d{4}-\d\d-\d\d [\d:,]+ - INFO - Category: )",
                    re.M | re.S)


def token_lengths(tag: str, version: str, conv: int, result: dict) -> list[int]:
    """One count per question, in the order of the result file."""
    path = ROOT / f"results/extension/tokens_{tag}.json"
    saved = json.loads(path.read_text()) if path.exists() else {}
    key, questions = f"{version}/{conv}", result["individual_results"]
    if len(saved.get(key, [])) != len(questions):
        log = ROOT / f"logs/extension/{tag}_{version}_conv_{conv}.log"
        prompts = [p.rstrip("\n") for p in PROMPT.findall(log.read_text(errors="replace"))]
        if len(prompts) != len(questions) or any(q["question"] not in p for p, q in zip(prompts, questions)):
            raise ValueError(f"{log.name}: {len(prompts)} prompts do not match {len(questions)} questions")
        saved[key] = [len(ids) for ids in tokenizer(result["model"])(prompts, add_special_tokens=False)["input_ids"]]
        path.write_text(json.dumps(saved))
    return saved[key]


def tokenizer(model: str, _cache: dict = {}):
    if model not in _cache:
        from transformers import AutoTokenizer
        _cache[model] = AutoTokenizer.from_pretrained(model, local_files_only=True)  # vLLM already downloaded it
        _cache[model].model_max_length = 10**9  # only counting: no length warning
    return _cache[model]
