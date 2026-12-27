# Limitations of A-MEM, and which papers address them

Written on 26 December 2026 about *A-Mem: Agentic Memory for LLM Agents* ([arXiv:2502.12110](https://arxiv.org/abs/2502.12110)). It uses the paper, the authors' code, your saved results and later papers.

**In short:** we found 31 limitations. Later papers address 10 of them, 15 are partly addressed, and 6 still look open. Many newer systems beat A-MEM, but most of them replace its design. What remains open is mainly **how A-MEM's own rewriting behaves with small models**.

## How to read this file

**Is the limitation real?**

| Label | Meaning |
|---|---|
| **Stated** | The authors say it themselves |
| **Confirmed** | Visible in the paper, or in the code your repo uses |
| **Reported** | Measured by someone else; we did not repeat it |

"Confirmed" means that the behaviour exists. It does not mean that we know how much it hurts the scores.

**Is it solved?**

| Label | Meaning |
|---|---|
| **Addressed** | A paper offers a working fix or answers the question in its own tests |
| **Partly** | Only part of the problem is covered, or not for A-MEM |
| **Open** | We found no paper that solves it. A search can miss some |

## All limitations at a glance

| # | Limitation | Real? | Solved? | Closest work |
|---|---|---|---|---|
| 1 | [Quality depends on the language model](#1-quality-depends-on-the-language-model) | Stated | **Partly** | [SCG-MEM](https://arxiv.org/abs/2604.20117), [SYNAPSE](https://arxiv.org/abs/2601.02744), [A memory system for small models](https://arxiv.org/abs/2604.07798) |
| 2 | [Text only](#2-text-only) | Stated | **Addressed** | [M2A](https://arxiv.org/abs/2602.07624) |
| 3 | [Rewrites replace old information without a check or a copy](#3-rewrites-replace-old-information-without-a-check-or-a-copy) | Confirmed | **Addressed** | [EvoMem](https://arxiv.org/abs/2606.13681), [AnchorMem](https://arxiv.org/abs/2604.17377), [All-Mem](https://arxiv.org/abs/2603.19595) |
| 4 | [Rewrites do not record who or when](#4-rewrites-do-not-record-who-or-when) | Confirmed | **Partly** | [SpeakerMem-R1](https://arxiv.org/abs/2609.26780), [Mem++](https://arxiv.org/abs/2610.02002), [The false-merge study](https://arxiv.org/abs/2612.25673) |
| 5 | ["No update" can be read as "update"](#5-no-update-can-be-read-as-update) | Confirmed | **Open** | [SCG-MEM](https://arxiv.org/abs/2604.20117) |
| 6 | [One decision covers all five old notes](#6-one-decision-covers-all-five-old-notes) | Confirmed | **Partly** | [LightMem](https://arxiv.org/abs/2510.18866), [SAGE](https://arxiv.org/abs/2605.30711) |
| 7 | [Meaningless text can be saved as a context](#7-meaningless-text-can-be-saved-as-a-context) | Confirmed | **Open** | [MemTrace](https://arxiv.org/abs/2605.28732) |
| 8 | [Old notes have two different numbers](#8-old-notes-have-two-different-numbers) | Confirmed | **Open** | None found |
| 9 | [Keywords are never updated](#9-keywords-are-never-updated) | Confirmed | **Partly** | [Schema-Mem](https://arxiv.org/abs/2612.03541) |
| 10 | [Links go one way](#10-links-go-one-way) | Confirmed | **Addressed** | [MAGMA](https://arxiv.org/abs/2601.03236), [All-Mem](https://arxiv.org/abs/2603.19595) |
| 11 | [Links have no type, reason or strength, and never change](#11-links-have-no-type-reason-or-strength-and-never-change) | Confirmed | **Addressed** | [MAGMA](https://arxiv.org/abs/2601.03236), [HeLa-Mem](https://arxiv.org/abs/2604.16839), [FluxMem](https://arxiv.org/abs/2605.28773) |
| 12 | [Linked notes are added without checking the question](#12-linked-notes-are-added-without-checking-the-question) | Confirmed | **Addressed** | [MAGMA](https://arxiv.org/abs/2601.03236), [All-Mem](https://arxiv.org/abs/2603.19595), [SmartSearch](https://arxiv.org/abs/2603.15599) |
| 13 | [Search misses notes that memory contains](#13-search-misses-notes-that-memory-contains) | Reported | **Partly** | [CABLE](https://arxiv.org/abs/2608.17911), [All-Mem](https://arxiv.org/abs/2603.19595), [SYNAPSE](https://arxiv.org/abs/2601.02744) |
| 14 | [Search uses generated keywords, not the question](#14-search-uses-generated-keywords-not-the-question) | Confirmed | **Partly** | [Neuromem](https://arxiv.org/abs/2602.13967), [SmartSearch](https://arxiv.org/abs/2603.15599) |
| 15 | [The search index can be out of date](#15-the-search-index-can-be-out-of-date) | Confirmed | **Open** | [AnchorMem](https://arxiv.org/abs/2604.17377) |
| 16 | [Dates are not used in search](#16-dates-are-not-used-in-search) | Confirmed | **Addressed** | [TSM](https://arxiv.org/abs/2601.07468), [MAGMA](https://arxiv.org/abs/2601.03236), [Mem++](https://arxiv.org/abs/2610.02002) |
| 17 | [The code searches for old notes differently from the paper](#17-the-code-searches-for-old-notes-differently-from-the-paper) | Confirmed | **Open** | None found |
| 18 | [Building memory needs many LLM calls](#18-building-memory-needs-many-llm-calls) | Confirmed | **Addressed** | [LightMem](https://arxiv.org/abs/2510.18866), [LycheeMemory V2](https://arxiv.org/abs/2608.12990), [SAGE](https://arxiv.org/abs/2605.30711) |
| 19 | [The same text is sent and written again](#19-the-same-text-is-sent-and-written-again) | Confirmed | **Partly** | [LycheeMemory V2](https://arxiv.org/abs/2608.12990), [LightMem](https://arxiv.org/abs/2510.18866) |
| 20 | [Messages are processed one at a time](#20-messages-are-processed-one-at-a-time) | Confirmed | **Addressed** | [MemForest](https://arxiv.org/abs/2605.23986), [LightMem](https://arxiv.org/abs/2510.18866) |
| 21 | [Nothing is ever deleted or merged](#21-nothing-is-ever-deleted-or-merged) | Confirmed | **Partly** | [FadeMem](https://arxiv.org/abs/2601.18642), [All-Mem](https://arxiv.org/abs/2603.19595), [HeLa-Mem](https://arxiv.org/abs/2604.16839) |
| 22 | [Errors are hidden](#22-errors-are-hidden) | Confirmed | **Partly** | [MemTrace](https://arxiv.org/abs/2605.28732) |
| 23 | [Results change from run to run](#23-results-change-from-run-to-run) | Confirmed | **Partly** | [Mem++](https://arxiv.org/abs/2610.02002) |
| 24 | [Rewriting was tested alone with only one model](#24-rewriting-was-tested-alone-with-only-one-model) | Confirmed | **Open** | [The memory cost study](https://arxiv.org/abs/2606.06448), [Neuromem](https://arxiv.org/abs/2602.13967), [SAGE](https://arxiv.org/abs/2605.30711) |
| 25 | [No error bars](#25-no-error-bars) | Confirmed | **Partly** | [Mem++](https://arxiv.org/abs/2610.02002), [The LoCoMo audit](https://github.com/dial481/locomo-audit) |
| 26 | [The score for trap questions rewards the wrong answer](#26-the-score-for-trap-questions-rewards-the-wrong-answer) | Confirmed | **Partly** | [SYNAPSE](https://arxiv.org/abs/2601.02744), [MAGMA](https://arxiv.org/abs/2601.03236) |
| 27 | [The test gives the model extra help](#27-the-test-gives-the-model-extra-help) | Confirmed | **Partly** | [MAGMA](https://arxiv.org/abs/2601.03236) |
| 28 | [Scores are measured only at the end](#28-scores-are-measured-only-at-the-end) | Confirmed | **Partly** | [Neuromem](https://arxiv.org/abs/2602.13967) |
| 29 | [The scaling test leaves out the main cost](#29-the-scaling-test-leaves-out-the-main-cost) | Confirmed | **Addressed** | [The memory cost study](https://arxiv.org/abs/2606.06448), [The raw-history study](https://arxiv.org/abs/2610.24671) |
| 30 | [No standard search baseline in the main table](#30-no-standard-search-baseline-in-the-main-table) | Confirmed | **Addressed** | [The raw-history study](https://arxiv.org/abs/2610.24671) |
| 31 | [LoCoMo itself contains wrong answers](#31-locomo-itself-contains-wrong-answers) | Reported | **Partly** | [The LoCoMo audit](https://github.com/dial481/locomo-audit) |

## The best open questions for your project

| Open question | Limitations | Why it suits you |
|---|---|---|
| Does rewriting help or hurt with 1B to 3B models? | [24](#24-rewriting-was-tested-alone-with-only-one-model), [3](#3-rewrites-replace-old-information-without-a-check-or-a-copy) | You already run these models, and a clear answer is useful either way |
| Does rewriting put facts on the wrong person or date? | [4](#4-rewrites-do-not-record-who-or-when) | Your results already show that models confuse people |
| How often is "no update" read as "update"? | [5](#5-no-update-can-be-read-as-update), [7](#7-meaningless-text-can-be-saved-as-a-context) | The bug is confirmed and the fix is small |

**Recommendation:** make the first question your main study, use the second to explain what goes wrong, and add the third as a small fix. Avoid new link types, time-based search and general cost reduction as your main idea, because several papers already cover them.

---

# Stated by the authors

## 1. Quality depends on the language model

**Stated · Partly**

Different models write different descriptions and links (Section 6 of the paper). Everything built on a bad note is then affected, which matters most for small models.

**Papers**

- [SCG-MEM](https://arxiv.org/abs/2604.20117) limits the model to valid memory keys when it searches. On LoCoMo it beats A-MEM with small models: Qwen 1.5B 37.9 against 28.1 F1, Qwen 3B 41.5 against 21.3, Llama 1B 44.7 against 31.1.
- [SYNAPSE](https://arxiv.org/abs/2601.02744) also reports gains with small models: Qwen 1.5B 35.9 against 20.4 F1, and Qwen 3B 36.6 against 16.2.
- [A memory system for small models](https://arxiv.org/abs/2604.07798) (also named LightMem) reports about 2.5 points more F1 than A-MEM on average. We could read only its abstract.

**Still open:** These systems replace A-MEM's design. From what we read, they do not show which part of A-MEM fails when the model is small: creating notes, rewriting them, or answering.

## 2. Text only

**Stated · Addressed**

Images and audio are not handled directly. In the LoCoMo code, an image is replaced by its text caption.

**Papers**

- [M2A](https://arxiv.org/abs/2602.07624) stores the image itself, a caption and a separate image embedding. On LoCoMo conversations with added images, it scores 44.6% against 36.3% for A-MEM with GPT-4o-mini.

**Still open:** We did not find audio support that was compared with A-MEM.

---

# Updating old notes

## 3. Rewrites replace old information without a check or a copy

**Confirmed · Addressed**

When a new message updates an old note, the new `context` and `tags` replace the old ones if they are not empty ([code](https://github.com/senghok510/a-mem_reproduce/blob/4c609be69a8f554af8f9a194e8d9de48ad5170ff/a_mem/memory_layer_robust.py#L558-L561)). Nobody checks them, and the old values are lost. The field `evolution_history` exists but is never filled. The original message is kept.

*Invented example:* the context "Anna is unhappy at work" becomes "Anna was fired". The false version is saved and the true one is gone.

**Papers**

- [EvoMem](https://arxiv.org/abs/2606.13681) is the closest, because it is **built on A-MEM**. It saves the content before and after each change, with the reason and evidence, and searches this history when answering. Its LoCoMo average rises from 39.7 to 43.0 over six large models.
- [AnchorMem](https://arxiv.org/abs/2604.17377) never rewrites. It keeps the original message fixed and uses small facts to find it. With Qwen 7B it scores 46.3 against 33.4 F1.
- [All-Mem](https://arxiv.org/abs/2603.19595) archives old versions instead of deleting them. It scores 52.2 against 34.6 F1 with GPT-4o-mini.
- ["Useful Memories Become Faulty"](https://arxiv.org/abs/2605.12978) shows that repeated rewriting can make memory worse than having none, but it does not test A-MEM.

**Still open:** Keeping a copy is solved. We found no test of A-MEM with rewriting **on, off, and with the original kept** on 1B to 3B models. EvoMem also keeps a history, but it does not stop a wrong rewrite from being saved.

## 4. Rewrites do not record who or when

**Confirmed · Partly**

A note has no field for the person. The name is only inside the message, joined to the next word: `Speaker Annasays : …` ([code](https://github.com/senghok510/a-mem_reproduce/blob/4c609be69a8f554af8f9a194e8d9de48ad5170ff/a_mem/test_advanced_robust.py#L282)). The rewrite prompt has no rule to keep people apart ([code](https://github.com/senghok510/a-mem_reproduce/blob/4c609be69a8f554af8f9a194e8d9de48ad5170ff/a_mem/llm_text_parsers.py#L180-L201)), and it does not give the date of the new message.

*Invented example:* Ben says "I want a pet". Later, Anna says "I adopted a beagle". Ben's note could be rewritten as "Ben adopted a beagle".

This effect is **suspected**. We have not yet seen it in real rewritten notes.

**Papers**

- [SpeakerMem-R1](https://arxiv.org/abs/2609.26780) stores who gave each fact and whom it is about. It scores 67.3% against 48.4% for A-MEM on LoCoMo without the trap questions. It needs a specially trained writer model.
- [Mem++](https://arxiv.org/abs/2610.02002) keeps every version with its date, so it can answer "what was true then?". On the questions that need this, A-MEM scored only 20.7.
- [The false-merge study](https://arxiv.org/abs/2612.25673) measures different people being merged into one in Mem0, Graphiti and Cognee. It does not test A-MEM.
- [EvoMem](https://arxiv.org/abs/2606.13681) stores the time of each change and the message that caused it.

**Still open:** We found nobody who measured **how often A-MEM's own rewriting moves a fact to the wrong person or date**, or who fixed it inside A-MEM without training a model.

## 5. "No update" can be read as "update"

**Confirmed · Open**

If the model's reply is not in the exact format, the code searches the whole text for "strengthen" and "update" ([code](https://github.com/senghok510/a-mem_reproduce/blob/4c609be69a8f554af8f9a194e8d9de48ad5170ff/a_mem/llm_text_parsers.py#L254-L264)). We tested this:

| Model reply | Understood as |
|---|---|
| `DECISION: NO_EVOLUTION` | No update (correct) |
| `DECISION: NO_EVOLUTION. There is no need to strengthen links or update neighbors.` | Strengthen and update (wrong) |

**Papers**

- No paper we found reports this bug.
- The general cure is known: force the model to choose from fixed options. [SCG-MEM](https://arxiv.org/abs/2604.20117) uses this idea for memory search, and your vLLM version supports it.

**Still open:** How often real models trigger the bug, and whether fixing it improves answers or saves calls. The authors' GitHub issues could not be fully checked, so look there before calling it new.

## 6. One decision covers all five old notes

**Confirmed · Partly**

The model cannot choose to update one note and leave another. After "update", it must write all five again, repeating the old text where nothing changes ([code](https://github.com/senghok510/a-mem_reproduce/blob/4c609be69a8f554af8f9a194e8d9de48ad5170ff/a_mem/llm_text_parsers.py#L180-L201)). A small model may copy it badly.

**Papers**

- [LightMem](https://arxiv.org/abs/2510.18866) gives each stored entry its own list of possible updates, so entries are handled separately.
- [SAGE](https://arxiv.org/abs/2605.30711) is **built on A-MEM** and skips messages that bring nothing new. It avoids 16 to 18% of the update work, but when an update runs, all five notes are still rewritten.

**Still open:** A version of A-MEM that rewrites only the notes that need it.

## 7. Meaningless text can be saved as a context

**Confirmed · Open**

We tested the parser: "Same as before." and the template text "updated context sentence" are both accepted as real contexts. One Qwen 3B answer in your results is exactly `tag1, tag2, tag3`, which is template text. That is a hint, not proof.

**Papers**

- [MemTrace](https://arxiv.org/abs/2605.28732) can trace a wrong answer back to a bad update, but only afterwards, and it was not tested on A-MEM.

**Still open:** A check before saving, and a count of how often this happens with small models.

## 8. Old notes have two different numbers

**Confirmed · Open**

The prompt shows each note's memory number, such as 57, but expects answers numbered 0 to 4. `NEIGHBOR 57` is silently ignored. When memory numbers are 0 to 4, the wrong note can be updated.

Your runs also counted invalid links, which may partly come from this: 1,238 for Qwen 3B, 186 for Qwen 1.5B and 30 for Llama 1B, over 5,882 messages.

**Papers**

- No paper we found discusses this. It is a coding problem more than a research problem.

**Still open:** Using one clear label for each note, then counting invalid links again. This is a small fix, best combined with another idea.

## 9. Keywords are never updated

**Confirmed · Partly**

The paper says context, keywords and tags can all change (Section 3.3), but the code changes only context and tags. After a rewrite, a note's keywords may no longer match its context.

**Papers**

- [Schema-Mem](https://arxiv.org/abs/2612.03541) updates both the content and the keywords of old entries. It scores higher than A-MEM on all four question types it reports, such as 30.8 against 27.0 F1 on multi-hop with GPT-4o-mini.

**Still open:** Whether updating keywords helps inside A-MEM. We found no separate test.

---

# Links

## 10. Links go one way

**Confirmed · Addressed**

A new note links to older notes, but not the reverse ([code](https://github.com/senghok510/a-mem_reproduce/blob/4c609be69a8f554af8f9a194e8d9de48ad5170ff/a_mem/memory_layer_robust.py#L525-L532)). If search finds an old note, its links do not lead to later news.

**Papers**

- [MAGMA](https://arxiv.org/abs/2601.03236) uses two-way links for similar events, plus time, cause and person links. It scores 0.70 against 0.58 for A-MEM.
- [All-Mem](https://arxiv.org/abs/2603.19595) links old and new versions of the same fact.

**Still open:** The simplest version: following A-MEM's existing links both ways, with nothing else changed.

## 11. Links have no type, reason or strength, and never change

**Confirmed · Addressed**

A link is only a note number. It does not say why two notes are connected, and it is never weighted, revised or removed.

**Papers**

- [MAGMA](https://arxiv.org/abs/2601.03236) gives links a type: time, cause, meaning or person.
- [HeLa-Mem](https://arxiv.org/abs/2604.16839) strengthens links between notes found together and weakens unused ones. With GPT-4o-mini it scores 40.1 against 27.0 F1 on multi-hop.
- [FluxMem](https://arxiv.org/abs/2605.28773) adds and removes links using feedback.
- [CABLE](https://arxiv.org/abs/2608.17911) is **added to A-MEM**. It creates links to useful notes that normal search would miss, and gains 1 to 6 points.

**Still open:** Little is left here. This area is crowded, so we do not recommend it.

## 12. Linked notes are added without checking the question

**Confirmed · Addressed**

When a note is found, its linked notes are added in stored order ([code](https://github.com/senghok510/a-mem_reproduce/blob/4c609be69a8f554af8f9a194e8d9de48ad5170ff/a_mem/memory_layer_robust.py#L461-L474)). They are not ranked by the question and can repeat. Your repo's notes record about 11,700 tokens of context on average with k=50.

**Papers**

- [MAGMA](https://arxiv.org/abs/2601.03236) follows only the links that fit the question.
- [All-Mem](https://arxiv.org/abs/2603.19595) limits how far links are followed and how many notes are kept.
- [SmartSearch](https://arxiv.org/abs/2603.15599) ranks results and cuts them to a size limit. It does not mention A-MEM in the text we read.

**Still open:** A simple version inside A-MEM: remove repeats, rank by the question and set a limit. Useful, but not very new.

---

# Search

## 13. Search misses notes that memory contains

**Reported · Partly**

In [the raw-history study](https://arxiv.org/abs/2610.24671), A-MEM scored 21 to 22 points higher when given the right notes than with its best search (BEAM-100K). Simple search over the raw messages beat A-MEM on both benchmarks.

**Papers**

- [CABLE](https://arxiv.org/abs/2608.17911) raises A-MEM from 71.2 to 74.8 on LoCoMo with Qwen3.5-27B.
- [All-Mem](https://arxiv.org/abs/2603.19595) finds the right evidence more often: 46.6% against 31.9% in the top five on LoCoMo.
- [SYNAPSE](https://arxiv.org/abs/2601.02744) combines word search, meaning search and links: 40.5 against 33.3 F1 with GPT-4o-mini.

**Still open:** The gap is smaller, not closed. In All-Mem's own test, more than half of the evidence is still missing from the top five.

## 14. Search uses generated keywords, not the question

**Confirmed · Partly**

An LLM turns each question into keywords, and only those are searched ([code](https://github.com/senghok510/a-mem_reproduce/blob/4c609be69a8f554af8f9a194e8d9de48ad5170ff/a_mem/test_advanced_robust.py#L99-L116)). This costs one extra call per question and can lose meaning.

**Papers**

- [Neuromem](https://arxiv.org/abs/2602.13967) found little or no gain from keyword queries, in tests not specific to A-MEM.
- [SmartSearch](https://arxiv.org/abs/2603.15599) builds its search words without an LLM and reports 91.9% on LoCoMo, with a different scoring setup.

**Still open:** A direct comparison inside A-MEM of question, keywords, and both. It is cheap, because saved memories can be reused.

## 15. The search index can be out of date

**Confirmed · Open**

After a rewrite, the note's search embedding is refreshed only every 100 evolutions ([code](https://github.com/senghok510/a-mem_reproduce/blob/4c609be69a8f554af8f9a194e8d9de48ad5170ff/a_mem/memory_layer_robust.py#L404-L407)). Up to 99 evolutions can be missing when questions start. The refresh also uses a different text format. The option `--refresh_index` updates it immediately, but is off by default.

**Papers**

- [AnchorMem](https://arxiv.org/abs/2604.17377) avoids the problem by never changing the original messages.
- We found no paper that measures this problem in A-MEM.

**Still open:** How much the old index costs in accuracy. This is easy to test, but the effect may be small.

## 16. Dates are not used in search

**Confirmed · Addressed**

Dates are stored and shown to the model, but they are not part of the searched text or the ranking.

**Papers**

- [TSM](https://arxiv.org/abs/2601.07468) filters and ranks by the time mentioned in the question. It scores 76.7% against 64.2% for A-MEM on LoCoMo with GPT-4o-mini.
- [MAGMA](https://arxiv.org/abs/2601.03236) finds the time period in the question first. On time questions it scores 0.65 against 0.47.
- [Mem++](https://arxiv.org/abs/2610.02002) can ignore everything recorded after a given date.

**Still open:** Little is left as a main idea. This area is crowded.

## 17. The code searches for old notes differently from the paper

**Confirmed · Open**

In the paper (Equations 3 to 5), a new note is compared using its message, keywords, tags and context. The code uses only the message text ([code](https://github.com/senghok510/a-mem_reproduce/blob/4c609be69a8f554af8f9a194e8d9de48ad5170ff/a_mem/memory_layer_robust.py#L487)). Short messages such as "Yes, finally did it!" give little to search with.

**Papers**

- We found no paper that reports or tests this difference.

**Still open:** Whether the paper's version works better. It is a one-line change, but memory must be built again. It suits the reproduction part of your report.

---

# Cost and speed

## 18. Building memory needs many LLM calls

**Confirmed · Addressed**

In the plain-text version you use, a message normally needs 2 to 4 calls: create, decide, and possibly link and update. The authors' older version uses about 2.

**Reported cost:** about 988 calls and 215 minutes per conversation on LongMemEval-S ([the raw-history study](https://arxiv.org/abs/2610.24671)).

**Not confirmed:** `CLAUDE.md` says 3.6 to 3.9 calls per message, but not how it was measured. Do not use it in the report yet.

**Papers**

- [LightMem](https://arxiv.org/abs/2510.18866) groups messages by topic and handles them together. It reports up to 38 times fewer tokens than the systems it compares with, and up to 68.6% against 62.6% accuracy on LongMemEval-S.
- [LycheeMemory V2](https://arxiv.org/abs/2608.12990) makes one call per topic segment. It uses 86% fewer building tokens than A-MEM and scores 89.2% against 68.8% on LoCoMo.
- [SAGE](https://arxiv.org/abs/2605.30711) is **built on A-MEM** and skips 16 to 18% of the update work, with scores staying within about 2 points.

**Still open:** Most of the cost problem is solved by other systems. For A-MEM itself, only skipping has been tested.

## 19. The same text is sent and written again

**Confirmed · Partly**

The five old notes can be sent in up to three prompts, and the update writes all five again even if only one changed.

**Papers**

- The authors' older version already joins the last three steps in one call, but still rewrites every note.
- [LycheeMemory V2](https://arxiv.org/abs/2608.12990) and [LightMem](https://arxiv.org/abs/2510.18866) avoid much of the repetition by grouping messages.

**Still open:** One call that returns only the notes that changed. We found no test of this in A-MEM.

## 20. Messages are processed one at a time

**Confirmed · Addressed**

Each message waits for the previous one. Creating a note uses only its own message, so that part could run in parallel. Updating depends on earlier notes.

**Papers**

- [MemForest](https://arxiv.org/abs/2605.23986) reads messages in parallel and reports that step 26.8 times faster. It does not compare with A-MEM.
- [LightMem](https://arxiv.org/abs/2510.18866) updates its entries in parallel, after the conversation.

**Still open:** Applying it to A-MEM is mostly engineering.

---

# Memory growth

## 21. Nothing is ever deleted or merged

**Confirmed · Partly**

Every message becomes a note, including greetings. The code has fields for importance, number of uses and last use ([code](https://github.com/senghok510/a-mem_reproduce/blob/4c609be69a8f554af8f9a194e8d9de48ad5170ff/a_mem/memory_layer_robust.py#L314-L318)), but never uses them.

**Papers**

- [FadeMem](https://arxiv.org/abs/2601.18642) lets unused memories fade. It uses 45% less storage and still scores slightly above Mem0. It does not compare with A-MEM.
- [All-Mem](https://arxiv.org/abs/2603.19595) merges repeated notes and hides old ones.
- [HeLa-Mem](https://arxiv.org/abs/2604.16839) can remove weak notes, but found that this made almost no difference on LoCoMo.

**Still open:** Whether forgetting helps A-MEM. LoCoMo chats are probably too short to show it.

---

# Reliability

## 22. Errors are hidden

**Confirmed · Partly**

When a call fails, the program continues with a fallback or an empty answer. Many failures are counted, but cut-off replies and ignored updates are not. In your first k=50 run, 1,900 of 1,986 answers were empty and the run still finished.

**Papers**

- [MemTrace](https://arxiv.org/abs/2605.28732) finds which memory step caused a wrong answer. Its best version names the right error type 54% of the time, and it was not tested on A-MEM.

**Still open:** Clear error counts inside A-MEM for each step.

## 23. Results change from run to run

**Confirmed · Partly**

Most calls use temperature 0.7 without a fixed seed. The same chat can give different notes, links and answers. The `--seed` option only changes the order of the two choices in trap questions.

**Papers**

- [Mem++](https://arxiv.org/abs/2610.02002) reports A-MEM with a spread across runs on its own benchmark (44.5 ± 0.3).

**Still open:** The spread on LoCoMo with small models. You could measure it by repeating a run.

---

# How the paper tests A-MEM

## 24. Rewriting was tested alone with only one model

**Confirmed · Open**

Table 3 switches off links and rewriting with GPT-4o-mini only. Rewriting helped there: multi-hop F1 rose from 21.35 to 27.02.

**Papers**

- [The memory cost study](https://arxiv.org/abs/2606.06448) reports that A-MEM gets gradually worse as the building model gets smaller, but does not switch rewriting off.
- [Neuromem](https://arxiv.org/abs/2602.13967), [SAGE](https://arxiv.org/abs/2605.30711) and [MEMPROBE](https://arxiv.org/abs/2609.30558) test A-MEM, but not with rewriting on and off.

**Still open:** **Does rewriting still help with 1B to 3B models?** We found no answer.

## 25. No error bars

**Confirmed · Partly**

The paper's own checklist answers "No" to reporting statistical significance, because repeated calls would cost more.

**Papers**

- [Mem++](https://arxiv.org/abs/2610.02002) reports a spread for A-MEM on one new benchmark.
- [The LoCoMo audit](https://github.com/dial481/locomo-audit) estimates that 56% of the comparisons between neighbouring systems, by question type, are too close to call.

**Still open:** Error bars for A-MEM on LoCoMo with small models.

## 26. The score for trap questions rewards the wrong answer

**Confirmed · Partly**

According to the authors' code, the paper compares answers to trap questions with the trap answer. A model that correctly says "not mentioned" scores close to 0.

**Papers**

- [SYNAPSE](https://arxiv.org/abs/2601.02744) refuses when nothing fits well and reports 96.6. The A-MEM score beside it (50.0) matches the A-MEM paper, where a high score means being misled. The two numbers may not be comparable.
- [MAGMA](https://arxiv.org/abs/2601.03236) uses an LLM as judge instead: 0.74 against 0.62.

**Still open:** A fair refusal score for A-MEM with small models. You already have one in your results.

## 27. The test gives the model extra help

**Confirmed · Partly**

The code uses the known question type to choose the prompt. Trap questions become a choice between two answers. The paper also uses a different number of notes for some question types (Table 8). A real user's question has no such label.

**Papers**

- [MAGMA](https://arxiv.org/abs/2601.03236) works out the type of question by itself before searching.

**Still open:** A-MEM's score with one prompt and one setting for every question.

## 28. Scores are measured only at the end

**Confirmed · Partly**

All messages are stored before the first question. The paper does not show whether memory gets better or worse as the chat grows.

**Papers**

- [Neuromem](https://arxiv.org/abs/2602.13967) asks questions while the conversation is still arriving, and found that scores generally fall as memory grows. In the text we read, it gives no separate numbers for A-MEM's rewriting.

**Still open:** A curve over time for A-MEM with rewriting on and off.

## 29. The scaling test leaves out the main cost

**Confirmed · Addressed**

Table 4 reports search time and memory size, but not the time to build memory. The size matches the embeddings alone (1,000 × 384 numbers × 4 bytes = 1.46 MB), so text and links do not seem to be counted.

**Papers**

- [The memory cost study](https://arxiv.org/abs/2606.06448) measured 11.76 hours and 19,230 model calls to build A-MEM's memory for 300 questions (LongMemEval, Qwen3-32B).
- [The raw-history study](https://arxiv.org/abs/2610.24671) also reports building time.

**Still open:** Nothing important. You can cite these numbers.

## 30. No standard search baseline in the main table

**Confirmed · Addressed**

Table 1 has no row for plain search over the raw messages. The closest is the version without links and rewriting in Table 3.

**Papers**

- [The raw-history study](https://arxiv.org/abs/2610.24671) made this comparison, and plain search won: 63.2% against 47.4% on LongMemEval-S with the same search model.

**Still open:** The same comparison with 1B to 3B models on LoCoMo.

## 31. LoCoMo itself contains wrong answers

**Reported · Partly**

[the LoCoMo audit](https://github.com/dial481/locomo-audit) says that 99 of 1,540 questions (6.4%) have a wrong correct answer. This affects every system tested on LoCoMo, not only A-MEM.

**Papers**

- [The LoCoMo audit](https://github.com/dial481/locomo-audit) lists the errors, so they can be excluded.

**Still open:** A-MEM's score on the corrected questions.

---

# Suspected problems, not yet shown

Test these before you present them as facts.

| Suspicion | How to check it | Related work |
|---|---|---|
| Rewrites put facts on the wrong person or date | Read rewritten notes beside the original messages | [the false-merge study](https://arxiv.org/abs/2612.25673), [LEDGER](https://arxiv.org/abs/2611.20927) (other systems) |
| Repeated rewriting makes a note worse each time | Save every version and compare them | ["Useful Memories Become Faulty"](https://arxiv.org/abs/2605.12978) (other systems) |
| Rewriting makes notes too similar | Compare their similarity before and after | [A 2026 study](https://arxiv.org/abs/2611.33184) found that similarity does not reliably predict lower accuracy |
| Small models almost always choose "update" | Count the decisions in one run | None found |
| One false message can spread to several notes | Add a false message and follow it | [A-MemGuard](https://arxiv.org/abs/2510.02373) defends agent memory, but we found no A-MEM test in it |

---

# A-MEM and the newer systems, side by side

Compare numbers **only within one row**. Papers use different models, questions and scoring, so A-MEM's own score changes a lot between rows.

| Paper | Test and model | A-MEM | New system | Built on A-MEM? |
|---|---|---|---|---|
| [EvoMem](https://arxiv.org/abs/2606.13681) | LoCoMo, exact match, average of six large models | 39.7 | 43.0 | **Yes** |
| [CABLE](https://arxiv.org/abs/2608.17911) | LoCoMo, LLM judge, Qwen3.5-27B | 71.2 | 74.8 | **Yes** |
| [SAGE](https://arxiv.org/abs/2605.30711) | LoCoMo, up to 8B models and GPT-4o-mini | Baseline | About the same, with 16 to 18% of update work skipped | **Yes** |
| [SCG-MEM](https://arxiv.org/abs/2604.20117) | LoCoMo, F1, Qwen 3B | 21.3 | 41.5 | No |
| [SYNAPSE](https://arxiv.org/abs/2601.02744) | LoCoMo, F1, Qwen 3B | 16.2 | 36.6 | No |
| [AnchorMem](https://arxiv.org/abs/2604.17377) | LoCoMo, F1, Qwen 7B | 33.4 | 46.3 | No |
| [All-Mem](https://arxiv.org/abs/2603.19595) | LoCoMo, F1, GPT-4o-mini | 34.6 | 52.2 | No |
| [MAGMA](https://arxiv.org/abs/2601.03236) | LoCoMo, LLM judge, GPT-4o-mini | 0.58 | 0.70 | No |
| [TSM](https://arxiv.org/abs/2601.07468) | LoCoMo, accuracy, GPT-4o-mini | 64.2 | 76.7 | No |
| [LycheeMemory V2](https://arxiv.org/abs/2608.12990) | LoCoMo, accuracy, GPT-4.1-mini | 68.8 | 89.2 | No |
| [SpeakerMem-R1](https://arxiv.org/abs/2609.26780) | LoCoMo without trap questions, accuracy | 48.4 | 67.3 | No |
| [Mem++](https://arxiv.org/abs/2610.02002) | LoCoMo, LLM judge, GPT-4o-mini | 52.5 | 77.4 | No |
| [LightMem](https://arxiv.org/abs/2510.18866) | LongMemEval-S, accuracy, GPT-4o-mini | 62.6 | 68.6 | No |
| [M2A](https://arxiv.org/abs/2602.07624) | LoCoMo with added images, GPT-4o-mini | 36.3 | 44.6 | No |

**Two warnings**
- These scores come from the authors of the new systems, who have a reason to make their own look good.
- Some papers copy A-MEM's numbers instead of running it. In [HeLa-Mem](https://arxiv.org/abs/2604.16839), the A-MEM row for Qwen **3B** matches the original paper's row for Qwen **1.5B**, so that comparison looks wrong.

---

# Evidence that A-MEM works well

- In the paper, rewriting raised multi-hop F1 from 21.35 to 27.02 with GPT-4o-mini.
- [MEMPROBE](https://arxiv.org/abs/2609.30558) found A-MEM the best of the six step-by-step memory systems it tested, with 88.4%, using Gemini models.
- Search speed is not a real problem here. LoCoMo has only 369 to 689 messages per chat, and LLM calls take far longer.

---

# What your saved results show

About 74% of LoCoMo's trap questions (332 of 446) ask about the wrong person. This is how often each model correctly refused, without also giving the trap answer:

| Model | Wrong-person traps (332) | Other traps (114) | Difference |
|---|---|---|---|
| Qwen 3B | 58% | 78% | 21 points |
| Qwen 1.5B | 24% | 40% | 16 points |
| Llama 1B | 44% | 49% | 5 points |

All three do worse on wrong-person traps, but the gap for Llama 1B is small. Each number comes from one run. This does **not** show that rewriting is the cause, because the model may simply ignore names.

*The table shared in the chat on 24 December had higher percentages, because it also counted replies that included the trap answer. Use the numbers above.*

---

# Limits of your reproduction, not of A-MEM

- Three of the paper's six models were run, once per setting.
- None of the baselines were run again.
- The k=50 answers for Qwen 3B were lost. The F1 and BLEU scores remain, but cannot be recalculated.
- You use plain-text prompts on vLLM. The paper used structured output, with Ollama for local models. The parser problems ([5](#5-no-update-can-be-read-as-update) and [7](#7-meaningless-text-can-be-saved-as-a-context)) were confirmed only in the plain-text version.

---

# How this was checked

- **Code:** `a_mem/` in your repo at commit `4c609be`. Your notes say it matches the authors' commit `f9a173d`.
- **Later papers:** read through an automatic summary tool, not line by line. **Open each paper and check the number before you cite it.**
- **Not checked:** we read only the abstract of [a paper on memory with small models](https://arxiv.org/abs/2604.07798), and could not open [a report on A-MEM's rewriting problems](https://github.com/THUIR/MemoryBench/issues/10). Read both before you call an idea new, because they are close to your topic.
- No experiment was run to write this file.
