"""Optional changes to the prompt that answers a question. The search and the stored memories stay the same.

    clear_speaker  "Speaker Audreysays : ..." becomes "Audrey said: ..." in the notes shown to the model
    check_person   adds CHECK just before the question, for every question type: a real system does not know
                   which questions are adversarial
    resolve_dates  "yesterday" becomes "yesterday [7 May 2023]" in the messages (dates.py), for every question type

Goal: with better retrieval, the model sees the message behind a trap question more often, and accepts it even
when another person said it. Usage: use_prompt(["clear_speaker", "check_person"]), after use_retrieval().
"""

import re

from extension.method.dates import add_dates
from extension.method.graph_retrieval import RobustAgenticMemorySystem, test_advanced_robust

CHECK = ("Each memory shows who said it. Before answering, check that the memory is about the same person "
         "as the question.")
SPEAKER = re.compile(r"memory content: Speaker (\S+?)says : ")
MESSAGE = re.compile(r"(talk start time:)(.*?)(memory content: )(.*?)(?=memory context: )", re.S)
Agent = test_advanced_robust.RobustAdvancedMemAgent


def add_check(prompt: str, question: str) -> str:
    """Upstream's prompts hold the question as "Question: ..." or, for Advers, right after the instruction."""
    for label, start in ((f"Question: {question}", 0), (f"answer the following question. {question}\n\nSelect", 31)):
        at = prompt.rfind(label)
        if at >= 0:
            at += start
            return prompt[:at] + CHECK + ("\n\n" if start == 0 else " ") + prompt[at:]
    raise ValueError("question not found in the prompt")


def use_prompt(changes: list[str]) -> None:
    if unknown := set(changes) - {"clear_speaker", "check_person", "resolve_dates"}:
        raise ValueError(f"unknown prompt changes: {sorted(unknown)}")
    if "clear_speaker" in changes:
        search = RobustAgenticMemorySystem.find_related_memories_raw
        RobustAgenticMemorySystem.find_related_memories_raw = (
            lambda self, query, k=5: SPEAKER.sub(r"memory content: \1 said: ", search(self, query, k)))
    if "resolve_dates" in changes:
        search_notes = RobustAgenticMemorySystem.find_related_memories_raw
        RobustAgenticMemorySystem.find_related_memories_raw = lambda self, query, k=5: MESSAGE.sub(
            lambda m: m[1] + m[2] + m[3] + add_dates(m[4], m[2]), search_notes(self, query, k))
    if "check_person" in changes:
        answer = Agent.answer_question

        def answer_question(self, question, *args, **kwargs):
            llm = self.memory_system.llm_controller.llm
            complete, sent = llm.get_completion, []

            def with_check(prompt, *a, **kw):
                sent.append(add_check(prompt, question))
                return complete(sent[-1], *a, **kw)

            # the keyword call goes through another controller, so only the answer prompt changes
            assert self.retriever_llm.llm is not llm
            llm.get_completion = with_check
            try:
                response, _, context = answer(self, question, *args, **kwargs)
            finally:
                del llm.get_completion
            assert len(sent) == 1
            return response, sent[0], context  # the result and the log hold the prompt that was really sent

        Agent.answer_question = answer_question
