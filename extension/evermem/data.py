"""EverMemBench-Dynamic (arXiv 2602.01313): 5 projects of company group chats, about 10,000 messages each.

Files: data/evermembench/dialogue_<01-05>.json and qa_<01-05>.json, from
https://huggingface.co/datasets/EverMind-AI/EverMemBench-Dynamic (<project>/dialogue.json, <project>/qa_<project>.json).

A session is one group on one day, in the order of the file. Its timestamp "2025-01-09, Group 1" is shown to the model
and tells the graph search which messages are neighbours, like a LoCoMo session.
"""

import json

from extension.common import ROOT

DATA = ROOT / "data" / "evermembench"
PROJECTS = ["01", "02", "03", "04", "05"]
KINDS = {"F_SH": "one fact", "F_MH": "several facts", "F_TP": "duration", "MA_C": "constraint", "MA_P": "proactivity",
         "MA_U": "update", "P_Style": "style", "P_Skill": "skill", "P_Title": "role"}


def load(project: str, limit: int) -> tuple[list[tuple[str, str]], list[dict]]:
    """The first `limit` messages as (text, timestamp), and the questions whose evidence is all among them."""
    messages, position = [], {}
    for day in json.loads((DATA / f"dialogue_{project}.json").read_text()):
        for group, turns in day["dialogues"].items():
            for m in turns or []:
                position[day["date"], group, str(m["message_index"])] = len(messages)
                messages.append((f"Speaker {m['speaker']}says : {m['dialogue']}", f"{day['date']}, {group}"))
    questions = []
    for q in json.loads((DATA / f"qa_{project}.json").read_text()):
        evidence = set()
        for r in q["R"] or []:
            for part in str(r["message_index"]).split(","):
                first, _, last = part.strip().partition("-")
                evidence |= {position[r["date"], r["group"], str(i)] for i in range(int(first), int(last or first) + 1)}
        if evidence and max(evidence) < limit:
            questions.append({"id": q["id"], "kind": KINDS["_".join(q["id"].split("_")[:2])], "question": q["Q"],
                              "answer": q["A"], "options": q["options"], "evidence": sorted(evidence)})
    return messages[:limit], questions
