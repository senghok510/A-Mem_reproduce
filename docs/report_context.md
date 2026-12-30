# Reproducing and extending A-Mem

## Abstract

A-Mem is a memory system for LLM agents that stores each message as a note, links related notes, and rewrites older notes as new ones arrive. We reproduced its results on the LoCoMo benchmark with four small open models. Outside the Adversarial category, 14 of 16 F1 scores are within about 5 points of the published values. We then replaced its question-time search with a graph algorithm, which combines a hybrid search (embeddings and BM25) with Personalized PageRank over neighbouring messages. On LoCoMo, it improves the average F1 without Adversarial questions by 6 to 10 points on the three models tested, with prompts 1.8 to 3.4 times shorter. With the same settings, it also improves on A-Mem on a subset of a second benchmark, EverMemBench. Its main weakness is that the model is misled more often on Adversarial questions.

## 1. Introduction

LLM agents need a memory to use information from long conversations. A-Mem (Xu et al., arXiv:2502.12110) builds this memory with the LLM itself. This report asks two questions:

1. Do the published A-Mem results hold when we run the authors' code on small open models?
2. Can a better search over the same memories improve the answers?

## 2. Scope

We reproduce the A-Mem rows of the paper's Table 1 (F1 and BLEU-1) for four of its six models, and score the same answers with the metrics of its Tables 5 and 6. We also test the paper's ablation (Table 3) on a small model. We did not run GPT-4o-mini or GPT-4o, and we did not rerun the baselines. The paper's token length and average ranking are not reproduced.

The extension changes only the search used to answer questions. The way memories are built stays the same.

## 3. Data

**LoCoMo-10** contains 10 long conversations between two people, with 5,882 messages and 1,986 questions in five categories.

| Category | Questions | What it tests |
|---|---|---|
| MultiHop | 282 | combining information from several messages |
| Temporal | 321 | dates and order of events |
| OpenDom | 96 | combining the conversation with general knowledge |
| SingleHop | 841 | a fact found in one place |
| Adversarial (Advers) | 446 | refusing a question that has no answer in the conversation |

**EverMemBench** (arXiv:2602.01313) contains company group chats with many people, in 5 projects of about 10,000 messages each. We use the first 2,500 messages of each project and the 432 questions (of 2,400) whose evidence lies in these messages: 112 with a written answer and 320 multiple choice.

## 4. Methods

### 4.1 A-Mem

A-Mem works in four steps:

1. **Note construction.** The LLM adds keywords, tags and a short context description to each message.
2. **Link generation (LG).** The LLM links the new note to similar older notes.
3. **Memory evolution (ME).** The LLM may rewrite the context and tags of these older notes.
4. **Retrieval.** To answer a question, the LLM first generates search keywords. The k closest notes by embedding similarity are given to the model, together with the notes linked to them.

### 4.2 Experimental setup

| | |
|---|---|
| Code | the authors' code, unmodified, in its plain-text version |
| Models | Qwen2.5-1.5B, Qwen2.5-3B, Llama-3.2-1B, Llama-3.2-3B (Instruct) |
| Embedding model | all-MiniLM-L6-v2 |
| Retrieval | k=10, except k=50 for Qwen2.5-3B OpenDom and k=20 for Llama-3.2-3B Temporal, as in the paper's Table 8 |
| Context limit | 8,192 tokens; 32,768 for Qwen2.5-3B at k=50, for Llama-3.2-3B, and for the extension |
| Temperature | 0.7; 0.5 for Adversarial questions |
| Hardware and server | one NVIDIA A2 16 GB GPU, vLLM 0.34.0 |
| Repeats | one run per setting for the reproduction, except the ablation (two or three runs) |

The larger context limit matters at k=50, where the retrieved text averaged about 11,700 tokens. With a limit of 8,192 tokens, 1,900 of 1,986 answers were empty, so we repeated this setting with 32,768.

### 4.3 Metrics

All scores are percentages, and differences are in points. F1 measures the word overlap with the reference answer. BLEU-1, ROUGE-2, ROUGE-L and METEOR also compare words. SBERT similarity compares meaning, but it is not a measure of accuracy: a wrong date can still score well.

Following the paper, Adversarial answers are scored against the incorrect trap answer. **A higher Adversarial score therefore means that the model was misled more often.** For this reason, averages are given without this category.

The 95% margins (±) are computed from the difference between two versions on each question. They cover the choice of questions, not the variation between runs.

### 4.4 Our extension: the graph algorithm

The graph algorithm replaces A-Mem's search:

1. Compare every note with the search text, by meaning (embeddings) and by words (BM25). Rescale both scores to 0-1 and add them: `S(n) = minmax(embedding) + minmax(BM25)`.
2. Start from the 3 best notes, with weights proportional to `S(n)^4`.
3. Spread the score over a graph with Personalized PageRank (restart probability 0.4). Connection weights are 1 between neighbouring messages of the same session, 0.5 between messages 2 apart, and 0.1 for A-Mem's links.
4. Combine both scores, `final(n) = 0.4 * minmax(S) + 0.6 * minmax(PageRank)`, and give the 10 (or 20) best notes to the model.

| | A-Mem | Graph algorithm (ours) |
|---|---|---|
| Search text | generated keywords | question + generated keywords |
| Search | embeddings | embeddings + BM25 with word stems, combined by score |
| Graph | adds the linked notes of each result | PageRank over neighbouring messages, plus weak A-Mem links |
| Notes shown | about 17 | 10 or 20 |

Neighbouring messages are connected because of how people talk: a question often resembles a message that asks the same thing, and the answer is in the next message. For example, "What type of games do Audrey's dogs like to play at the park?" matches a message in which Andrew asks exactly that. Audrey's reply, "Fetch and Frisbee", is only 32nd in the search but 5th after PageRank. A-Mem had not linked the two messages.

### 4.5 Choice of the settings: development set and test set

We split LoCoMo into two parts:

| | Conversations | Questions | Used for |
|---|---|---|---|
| Development set | 0-4 | 999 | choosing the settings |
| **Test set** | 5-9 | 987 | **main results** |

We compared several settings of the search on the development set and kept the best: the search text, the way the two scores are combined, the number and weights of the starting notes, the restart probability, the connection weights, and the balance between search and PageRank. The criterion was the share of evidence messages found, without generating answers, on the memories of three models (Llama-3.2-3B, Qwen2.5-3B and Qwen2.5-1.5B). During development we also looked at the evidence found on the test set twice, but the settings were chosen on the development set only.

The same settings are used for all models and for EverMemBench. A-Mem keeps the paper's usual k=10; we did not test whether other settings would improve it.

## 5. Reproduction results

### 5.1 Comparison with the paper

**Table 1. F1 of A-Mem on LoCoMo, our runs and the paper. "diff" is ours minus the paper.**

| Model | | MultiHop | Temporal | OpenDom | SingleHop | Advers |
|---|---|---|---|---|---|---|
| Qwen2.5-1.5B | ours | 17.43 | 23.73 | 11.76 | 26.53 | 58.92 |
| | paper | 18.23 | 24.32 | 16.48 | 23.63 | 46.00 |
| | diff | -0.80 | -0.59 | -4.72 | +2.90 | **+12.92** |
| Qwen2.5-3B | ours | 21.08 | 23.64 | 10.07* | 30.74 | 33.44 |
| | paper | 12.57 | 27.59 | 7.12 | 17.23 | 27.91 |
| | diff | **+8.51** | -3.95 | +2.95 | **+13.51** | +5.53 |
| Llama-3.2-1B | ours | 19.19 | 13.37 | 12.36 | 27.56 | 40.60 |
| | paper | 19.06 | 17.80 | 17.55 | 28.51 | 58.81 |
| | diff | +0.13 | -4.43 | -5.19 | -0.95 | **-18.21** |
| Llama-3.2-3B | ours | 21.27 | 23.91 | 11.55 | 31.96 | 44.58 |
| | paper | 17.44 | 26.38 | 12.53 | 28.14 | 42.04 |
| | diff | +3.83 | -2.47 | -0.98 | +3.82 | +2.54 |

\*Obtained with separately built memories, unlike the other four scores of this model.

![A-Mem on LoCoMo, our reproduction and the paper](../plots/locomo/reproduction/table1/table1_ours_vs_paper.png)

**Figure 1. F1 and BLEU-1 of A-Mem on LoCoMo, our runs and the paper.**

**Most scores reproduce approximately.** Outside the Adversarial category, 14 of 16 F1 scores are within about 5 points of the paper. Four of them are within 1 point: MultiHop and Temporal for Qwen2.5-1.5B, and MultiHop and SingleHop for Llama-3.2-1B.

**Qwen2.5-3B scores higher than reported**, on MultiHop (+8.5) and SingleHop (+13.5). In the paper, this model scores below Qwen2.5-1.5B on both categories; in our runs it scores above it. These gaps are too large to come from the choice of questions alone, and we could not identify their cause.

**A-Mem still compares well with the baselines.** On MultiHop, Temporal and SingleHop, our scores are above every baseline reported in the paper, for all four models. On OpenDom, this holds only for the two 3B models. This compares our runs with the paper's numbers, since we did not rerun the baselines.

**The pattern is similar under the other metrics.** The same answers scored with BLEU-1, ROUGE, METEOR and SBERT (Appendix A) show the same main gaps: Adversarial for Qwen2.5-1.5B and Llama-3.2-1B, and MultiHop and SingleHop for Qwen2.5-3B.

### 5.2 Size of the gaps

The margin due to the choice of questions is about ±2 to 3.5 points for MultiHop, Temporal and SingleHop, ±4 to 5 for OpenDom, which has only 96 questions, and ±4 for Adversarial. Several gaps are larger, such as Temporal for Llama-3.2-1B (-4.4).

Results also vary between runs. For Qwen2.5-1.5B, over three runs with the same settings, OpenDom varied by 5.2 points and the other categories by at most 1.9. We did not measure this for the other models.

Three causes are possible, but we did not test them: both the memories and the answers are generated with random sampling; the public code may differ from the version used for the paper; and the paper describes Ollama with structured output, while we use vLLM and the authors' plain-text version.

### 5.3 The Adversarial category

Adversarial questions have no valid answer in the conversation, usually because they name the wrong person. The model chooses between a trap answer and "Not mentioned in the conversation", which is correct.

For example, Caroline says that her necklace "stands for love, faith and strength". The question is "What does **Melanie's** necklace symbolize?" Qwen2.5-1.5B answers "love, faith, and strength" and scores 100 with the paper's scoring. Llama-3.2-1B correctly answers "Not mentioned in the conversation" and scores 0.

**Table 2. Behaviour of the models on the 446 Adversarial questions.**

| Model | Picked trap | Refused (correct) | Repeated both | Other | F1, paper scoring | F1, against refusal |
|---|---|---|---|---|---|---|
| Qwen2.5-1.5B | 48% | 28% | 13% | 10% | 58.9 | 38.8 |
| Qwen2.5-3B | 25% | 62% | 11% | 1% | 33.4 | 70.0 |
| Llama-3.2-1B | 33% | 45% | 12% | 10% | 40.6 | 54.4 |
| Llama-3.2-3B | 40% | 53% | 4% | 2% | 44.6 | 57.2 |

The two scorings give different rankings: Qwen2.5-3B refuses most often, yet it has the lowest score with the paper's scoring. The order of the two options also matters. Llama-3.2-1B scores 50.1 when the trap is listed first and 31.8 when it is second, and Qwen2.5-3B goes the other way (26.0 and 40.4). The other two models barely change. We therefore read the Adversarial gaps as differences in refusal behaviour, not in memory quality.

![Adversarial scores with the two references](../plots/locomo/reproduction/advers_protocol/advers_protocol.png)

**Figure 2. Adversarial scores of the same answers against the refusal and against the trap answer, next to the paper.**

### 5.4 Ablation: link generation and memory evolution

The paper reports large drops for GPT-4o-mini when link generation (LG) and memory evolution (ME) are removed. We tested the same claim on Qwen2.5-1.5B with k=10, on all 1,986 questions. Without ME, older notes are never rewritten. Without LG and ME, notes are also not linked, which is close to a standard search over single messages with added keywords.

**Table 3. F1 of the ablation on Qwen2.5-1.5B: average over the runs, lowest and highest run in brackets.**

| | MultiHop | Temporal | OpenDom | SingleHop | Advers |
|---|---|---|---|---|---|
| Full A-Mem (3 runs) | 18.03 (17.43-18.69) | 23.87 (23.73-24.13) | 14.01 (11.76-16.93) | 25.79 (25.26-26.53) | 60.16 (58.92-60.86) |
| Without ME (2 runs) | 17.23 (16.41-18.04) | 22.67 (22.10-23.24) | 14.13 (13.94-14.32) | 26.29 (25.86-26.72) | 59.20 (58.31-60.08) |
| Without LG and ME (3 runs) | 16.55 (15.78-17.43) | 25.95 (25.53-26.63) | 13.63 (12.38-15.89) | 25.75 (25.41-26.22) | 61.46 (60.70-62.18) |

**Table 4. F1 change from full A-Mem, with 95% margins. Each version is compared with full A-Mem over the same runs.**

| | MultiHop | Temporal | OpenDom | SingleHop | Advers | All non-Advers |
|---|---|---|---|---|---|---|
| Without ME (2 runs) | -1.1 ±2.0 | -1.3 ±2.2 | -1.0 ±2.8 | +0.9 ±1.4 | -1.6 ±2.9 | -0.1 ±1.0 |
| Without LG and ME (3 runs) | -1.5 ±1.5 | +2.1 ±2.0 | -0.4 ±2.2 | -0.0 ±1.2 | +1.3 ±2.5 | +0.1 ±0.8 |
| Paper, without ME (GPT-4o-mini) | -5.7 | -14.6 | -2.0 | -5.5 | -5.9 | |
| Paper, without LG and ME | -17.4 | -21.3 | -4.4 | -31.4 | -34.7 | |

![Ablation of A-Mem](../plots/locomo/reproduction/table3/table3_ablation.png)

**Figure 3. Ablation of A-Mem on Qwen2.5-1.5B (ours) and GPT-4o-mini (paper).**

**We measured no overall benefit from the two modules on this model.** Outside Adversarial, the average changes by -0.1 ±1.0 points without ME and by +0.1 ±0.8 without LG and ME. Without LG and ME, MultiHop was lower and Temporal was higher in all three runs, by about 2 points on average. Both changes are at the edge of their margins, so they are only hints.

**Evolution damages many notes with this model.** In two runs that we inspected, 50% and 52% of the 5,882 notes ended with the example text of the prompt, "updated context sentence", instead of a real context. This never happened without ME. It also affected 29% of the notes of Qwen2.5-3B, but none of those of Llama-3.2-3B. It may explain why evolution brings no benefit here, but we did not test this.

**Our result does not contradict the paper**, because the effect may depend on the model. Several explanations are possible, none of them tested:

- A larger model may produce better links and rewrites. With Qwen2.5-1.5B, only 47% of the notes had a link in the run we inspected.
- A small model may not find the useful information in the longer prompts that linked notes create.
- For GPT-4o-mini, the paper uses k=40 or 50 in its Table 1, against k=10 here, so links add much more text.
- The paper's version without LG and ME scores very low: 9.65 on MultiHop and 13.28 on SingleHop, against 16.55 and 25.75 for our much smaller model. The modules may have been removed in a different way.

## 6. Results of the graph algorithm on LoCoMo

All versions answer from the same memories, so only the search differs. A-Mem was run again for this comparison, so its scores differ slightly from Table 1.

### 6.1 Main results

**Table 5. Average F1 without Adversarial questions, A-Mem -> graph algorithm with 10 notes, first run.**

| Model | Test set (5-9) | All 10 conversations |
|---|---|---|
| Llama-3.2-1B | 20.5 -> 29.3 (+8.9 ±2.5) | 20.5 -> 29.1 (+8.6 ±1.7) |
| Llama-3.2-3B | 25.7 -> 35.5 (+9.8 ±2.5) | 26.0 -> 35.8 (+9.7 ±1.7) |
| Qwen2.5-1.5B | 23.4 -> 30.9 (+7.5 ±2.3) | 22.6 -> 30.4 (+7.8 ±1.5) |

The gain is similar on the test set and on all 10 conversations, so it does not come from choosing the settings on the test questions. It also holds when the answers are generated a second time from the same memories:

**Table 6. Gain in average F1 without Adversarial questions, over two runs (test set, 10 notes).**

| Model | First run | Second run | Mean | Prompt tokens, first run |
| --- | --- | --- | --- | --- |
| Llama-3.2-1B | +8.9 ±2.5 | +7.7 | **+8.3** | 2,656 -> 1,444 |
| Llama-3.2-3B | +9.8 ±2.5 | +9.2 | **+9.5** | 5,253 -> 1,530 |
| Qwen2.5-1.5B | +7.5 ±2.3 | +5.0 | **+6.3** | 2,840 -> 1,218 |

The average improves in all 10 conversations, on all three models and in both runs.

**Table 7. F1 change from A-Mem by category (test set, 10 notes, first run).**

| Model | MultiHop | Temporal | OpenDom | SingleHop | Advers (higher = misled more) |
|---|---|---|---|---|---|
| Llama-3.2-1B | +0.5 ±4.4 | +6.1 ±5.2 | -6.3 ±9.6 | +14.5 ±3.5 | +4.8 ±6.7 |
| Llama-3.2-3B | +1.3 ±4.5 | +4.6 ±4.3 | +1.4 ±7.6 | +15.6 ±3.9 | +21.2 ±6.7 |
| Qwen2.5-1.5B | -0.4 ±3.7 | +4.9 ±4.8 | +1.7 ±8.1 | +11.9 ±3.3 | +14.1 ±6.1 |

SingleHop improves the most, and Temporal also improves on every model. MultiHop and OpenDom show no clear change. The model is misled more often on Adversarial questions, clearly so for Llama-3.2-3B and Qwen2.5-1.5B.

ROUGE, METEOR and SBERT show the same pattern on the same answers: all 12 average gains are above their margins (Appendix B).

### 6.2 Detailed results for Llama-3.2-1B

**Table 8. F1 / BLEU-1 on all 10 conversations (1,986 questions), Llama-3.2-1B.**

| Version | MultiHop | Temporal | OpenDom | SingleHop | Advers | Average without Advers | Ranking | Prompt tokens |
|---|---|---|---|---|---|---|---|---|
| A-Mem | 16.7 / 13.0 | 12.3 / 7.9 | 14.8 / 12.0 | 25.6 / 18.2 | 37.5 / 30.1 | 20.5 / 14.7 | 3.2 / 3.4 | 2,687 |
| A-Mem, cut to 10 notes | 16.7 / 13.6 | 11.1 / 7.1 | 13.7 / 11.5 | 25.6 / 18.3 | 38.3 / 31.4 | 20.2 / 14.7 | 3.0 / 3.2 | 1,467 |
| **Graph algorithm, 10 notes** | 19.8 / 14.6 | 16.0 / 9.0 | 11.6 / 10.2 | 39.1 / 27.8 | 45.6 / 36.4 | **29.1 / 20.4** | 2.2 / 2.2 | **1,428** |
| Graph algorithm, 20 notes | 20.1 / 15.7 | 18.4 / 11.1 | 13.5 / 12.2 | 39.2 / 28.4 | 42.9 / 35.3 | 29.8 / 21.5 | 1.6 / 1.2 | 2,789 |

The average is over questions, so SingleHop has the largest influence. The ranking (F1 / BLEU-1) is the average place over the five categories among these four versions, and cannot be compared with the paper's ranking. A higher Adversarial score counts as better in this ranking. Tokens is the average length of the full answer prompt.

![Scores of the graph algorithm, Llama-3.2-1B](../plots/locomo/extension/table1/scores_llama3.2-1b_all.png)

**Figure 4. F1 and BLEU-1 of the graph algorithm and A-Mem, Llama-3.2-1B, all 10 conversations.**

![Changes with the graph algorithm, Llama-3.2-1B](../plots/locomo/extension/table1/change_llama3.2-1b_all.png)

**Figure 5. Evidence found, and F1 change from A-Mem with 95% margins, Llama-3.2-1B, all 10 conversations.**

With 10 notes, the average F1 rises from 20.5 to 29.1 (+8.6 ±1.7), while the prompt shrinks by 47%, from 2,687 to 1,428 tokens.

**The gain does not come from the shorter prompt.** A-Mem cut to 10 notes, without the linked notes, scores the same as A-Mem (-0.3 ±1.3).

**The gain comes with a better search.** Table 9 shows the share of the messages marked by LoCoMo as holding the answer that the search gives to the model.

**Table 9. Evidence found, all 10 conversations without Adversarial questions, Llama-3.2-1B.**

| Version | MultiHop | Temporal | OpenDom | SingleHop | All | Notes shown |
|---|---|---|---|---|---|---|
| A-Mem | 30% | 50% | 32% | 45% | 43% | 17 |
| A-Mem, cut to 10 notes | 24% | 46% | 27% | 42% | 39% | 10 |
| A-Mem, searching with question + keywords | 35% | 60% | 29% | 54% | 50% | 17 |
| **Graph algorithm, 10 notes** | 43% | 77% | 41% | 84% | **72%** | 10 |
| Graph algorithm, 20 notes | 57% | 84% | 51% | 90% | 80% | 20 |

More evidence does not always give a better answer. In OpenDom, the graph algorithm finds 41% of the evidence instead of 32%, but F1 does not improve. We did not test why.

### 6.3 Number of notes

**Table 10. Average F1 without Adversarial questions with 10 and 20 notes (test set, first run / second run).**

| Model | 10 notes | 20 notes | 20 minus 10, mean of both runs |
|---|---|---|---|
| Llama-3.2-1B | 29.3 / 29.6 | 30.9 / 29.4 | +0.7 ±1.6 |
| Llama-3.2-3B | 35.5 / 35.6 | 35.3 / 35.4 | -0.2 ±1.5 |
| Qwen2.5-1.5B | 30.9 / 29.4 | 31.6 / 30.9 | +1.1 ±1.4 |

The difference is not clear for any model. We recommend 10 notes, because the prompts are about half as long.

### 6.4 Ablation of the graph algorithm

Each version removes one part of the graph algorithm with 10 notes; the other settings stay the same.

**Table 11. F1 change when one part is removed, and evidence found (test set without Adversarial questions, first run).**

| Removed part | F1, Llama-3.2-1B | F1, Llama-3.2-3B | F1, Qwen2.5-1.5B | Evidence found (same order) |
|---|---|---|---|---|
| nothing (full method) | 29.3 | 35.5 | 30.9 | 71% / 72% / 72% |
| graph (PageRank) | -2.6 ±2.2 | -3.6 ±2.1 | -2.6 ±1.8 | 64% / 65% / 66% |
| BM25 | -6.8 ±2.4 | -6.8 ±2.5 | -6.3 ±2.1 | 51% / 55% / 49% |
| question in the search text | -7.5 ±2.3 | -6.1 ±2.1 | -4.2 ±1.9 | 52% / 52% / 53% |
| *A-Mem, for comparison* | -8.9 ±2.5 | -9.8 ±2.5 | -7.5 ±2.3 | 42% / 47% / 46% |

![Ablation of the graph algorithm](../plots/locomo/extension/table3/ablation.png)

**Figure 6. F1 change when one part of the graph algorithm is removed, on three models.**

**Every part helps on all three models**, but BM25 and the question in the search text matter more than the graph itself. The parts work together, so the losses cannot be added up.

**PageRank over the graph brings about a quarter to a third of the gain over A-Mem** in the first run, all of it on SingleHop. Its contribution was smaller in the second run (+2.1, +2.1 and +0.4 points for Llama-3.2-1B, Llama-3.2-3B and Qwen2.5-1.5B). Over both runs it is +2.4 ±1.6, +2.9 ±1.6 and +1.5 ±1.4 points, so it is positive on all three models but narrow for Qwen2.5-1.5B.

**A-Mem's links add almost nothing to this search.** Without them, the evidence found changes by 0.3 points or less on the test set. The graph works through neighbouring messages. We tested this on the evidence found, not on F1.

### 6.5 Why the model is misled more often

Adversarial questions usually change one detail of something true, often the person. A better search finds the real message more often, and with it the trap. For example, the question is "What is the name of **Andrew's** childhood dog?", but it is Audrey who says "That one is Max, my childhood dog". A-Mem did not find this message, and the model correctly refused. The graph algorithm found it, and the model answered "Max".

**Table 12. Adversarial questions, Llama-3.2-1B, all 10 conversations.**

| Version | Trap message shown | Advers F1 |
|---|---|---|
| A-Mem | 44% | 37.5 |
| Graph algorithm, 10 notes | 85% | 45.6 |
| Graph algorithm, 20 notes | 91% | 42.9 |

The questions where only the graph algorithm shows the trap message (196 of 446) account for 4.2 of the 8.1 points of increase. The rest is not explained. With 20 notes, the trap message is shown even more often but the score is lower, so this is not the only factor.

The graph itself is not the cause. Without it, the Adversarial score changes by -3.1 to +0.4 points, within the margins. On Llama-3.2-3B and Qwen2.5-1.5B, removing BM25 or the question lowers it by 9 to 15 points.

## 7. Second benchmark: EverMemBench

EverMemBench tests whether the graph algorithm works on other data: group chats with many people instead of a conversation between two. The settings are those of LoCoMo; none was chosen on this benchmark. We use Llama-3.2-3B both to build the memories, with the unmodified A-Mem method, and to answer. The answers use the benchmark's own prompts at temperature 0, in one run. Written answers are scored with F1, and multiple choice questions, which have four options, with accuracy.

**Table 13. Results on EverMemBench (432 questions), Llama-3.2-3B, 10 notes.**

| | A-Mem | Without the graph | Graph algorithm | Gain over A-Mem |
|---|---|---|---|---|
| Written answers, F1 | 32.2 | 37.8 | **39.3** | **+7.1 ±6.8** |
| Multiple choice, accuracy | 37.5 | 42.2 | **45.0** | **+7.5 ±5.4** |
| Evidence found | 15.1% | 16.2% | **18.8%** | +3.7 ±1.3 |
| Prompt tokens | 7,780 | 2,681 | **2,662** | 2.9 times shorter |

![Changes on EverMemBench](../plots/evermem/table1/change_llama3.2-3b_n2500.png)

**Figure 7. Evidence found, prompt length, and change from A-Mem with 95% margins on EverMemBench.**

![Scores on EverMemBench](../plots/evermem/table1/scores_llama3.2-3b_n2500.png)

**Figure 8. Scores by question type on EverMemBench.**

**The graph algorithm also improves on A-Mem here**, with prompts about 3 times shorter. Both gains are above their margins, but the one on written answers only just. On each of the two, it scores higher in 4 of the 5 projects. Always choosing the most frequent option would give 31.2% accuracy, so all versions are above that.

**The graph finds more evidence, but its own effect on the answers is not proven here.** Compared with the same search without the graph, it adds +2.7 ±0.6 points of evidence found, +1.5 ±3.3 F1 and +2.8 ±3.6 points of accuracy.

**Evidence found is much lower than on LoCoMo**, mainly because 417 of the 432 questions have more evidence messages (median 23) than the 10 notes we show.

**Table 14. Written answers by question type (number of questions), F1.**

| Written, F1 | A-Mem | Graph algorithm | Change |
|---|---|---|---|
| One fact (55) | 54.2 | 68.0 | +13.8 ±13.0 |
| Several facts (15) | 2.6 | 3.1 | +0.5 ±2.8 |
| Duration (42) | 14.0 | 14.7 | +0.7 ±5.7 |

**Table 15. Multiple choice by question type (number of questions), accuracy.**

| Multiple choice, accuracy | A-Mem | Graph algorithm | Change |
|---|---|---|---|
| Constraint (74) | 51.4 | 68.9 | +17.6 ±12.1 |
| Role (48) | 41.7 | 58.3 | +16.7 ±13.5 |
| Update (30) | 53.3 | 63.3 | +10.0 ±17.2 |
| Proactivity (87) | 23.0 | 27.6 | +4.6 ±9.0 |
| Style (36) | 27.8 | 30.6 | +2.8 ±16.5 |
| Skill (45) | 35.6 | 24.4 | -11.1 ±14.2 |

**The gain is uneven.** It is clear for single facts, constraints and roles. Skill goes down, within the margin. Questions on several facts and on durations stay hard for every version. For constraints and roles, the graph algorithm finds almost no more evidence than A-Mem (+0.8 ±2.7 and 0.0 ±2.8 points) but scores much higher. The shorter prompts may help here, but we did not test this.

## 8. Limitations

**Reproduction**

- We covered four of the six models and did not rerun the baselines.
- Except for Qwen2.5-1.5B, each result comes from one run, so we cannot separate the variation between runs from systematic differences.
- Without the authors' predictions, we cannot say what caused the gaps.
- Llama-3.2-3B ran with a larger context limit than the other models at k=10, so prompts that were too long for the others could still be answered.
- Our ablation covers one small model, with two or three runs per version.
- A few model calls failed: with Llama-3.2-3B, 6 of 5,882 messages were stored without evolution after repeated timeouts, and in the ablation, one answer failed because its prompt was too long and was scored 0.

**Graph algorithm**

- It was tested on three small models (1B to 3B), and no large one.
- On LoCoMo, A-Mem, the graph algorithm and the version without the graph have two runs; the other versions have one.
- For Llama-3.2-1B on the test set alone, only SingleHop, Temporal and the average show a clear gain.
- The ablation covers the graph, BM25 and the question. The other settings were not tested one by one on F1.
- We did not compare it with other retrieval methods.
- EverMemBench was tested with one model, one run and a quarter of the messages. With fewer messages there is less to search through, so the full benchmark is harder. Our scores cannot be compared with those of the EverMemBench paper, because we use F1 instead of its LLM judge for written answers, and a subset of the questions. The benchmark has no Adversarial questions, so it says nothing about that weakness.

## 9. Conclusion and future work

We reproduced the A-Mem results approximately for four small models: outside the Adversarial category, 14 of 16 F1 scores are within about 5 points of the paper. The main exception is Qwen2.5-3B, which scores higher than reported on two categories. On Qwen2.5-1.5B, we measured no overall benefit from link generation and memory evolution.

The graph algorithm answers better from the same memories, with shorter prompts. On LoCoMo it adds 6 to 10 points of F1 on average, and it also improves on A-Mem on a subset of EverMemBench. Most of the gain comes from the better search text and from BM25; the graph over neighbouring messages adds a smaller part. The cost is that small models are misled more often on Adversarial questions.

Future work should make the model check who said what before answering, test larger models, repeat the ablation of A-Mem on a model whose notes are not damaged by evolution, such as Llama-3.2-3B, and run the full EverMemBench.

## Appendix A. Other metrics of the reproduction

These tables score the same answers as Table 1, so they are not independent evidence.

**Table A1. BLEU-1.**

| Model | | MultiHop | Temporal | OpenDom | SingleHop | Advers |
|---|---|---|---|---|---|---|
| Qwen2.5-1.5B | ours | 12.93 | 18.63 | 10.96 | 19.74 | 54.54 |
|  | paper | 11.94 | 19.74 | 14.31 | 19.23 | 43.26 |
| Qwen2.5-3B | ours | 13.40 | 18.98 | 9.64* | 26.25 | 31.15 |
|  | paper | 9.01 | 25.07 | 7.28 | 13.12 | 25.15 |
| Llama-3.2-1B | ours | 14.65 | 8.24 | 11.45 | 19.99 | 33.35 |
|  | paper | 11.71 | 10.28 | 14.67 | 24.13 | 54.28 |
| Llama-3.2-3B | ours | 16.41 | 17.92 | 10.86 | 23.06 | 42.60 |
|  | paper | 11.74 | 19.50 | 11.83 | 23.87 | 40.60 |

\* Obtained with separately built memories, as in Table 1.

**Table A2. ROUGE-2 / ROUGE-L.**

| Model | | MultiHop | Temporal | OpenDom | SingleHop | Advers |
|---|---|---|---|---|---|---|
| Qwen2.5-1.5B | ours | 5.69 / 17.81 | 3.41 / 22.82 | 2.82 / 12.56 | 15.20 / 26.80 | 47.78 / 59.23 |
| | paper | 4.88 / 17.94 | 5.88 / 27.23 | 3.44 / 16.87 | 12.32 / 24.38 | 36.32 / 46.60 |
| Qwen2.5-3B | ours | 7.63 / 21.28 | 4.98 / 24.32 | 2.70 / 11.45 | 18.10 / 31.64 | 27.28 / 33.69 |
| | paper | 2.91 / 12.42 | 8.11 / 27.74 | 1.51 / 7.51 | 8.80 / 17.57 | 21.39 / 27.98 |
| Llama-3.2-1B | ours | 6.46 / 18.27 | 3.01 / 13.24 | 2.02 / 11.94 | 14.12 / 27.36 | 31.88 / 40.91 |
| | paper | 4.82 / 19.31 | 1.84 / 20.47 | 5.99 / 18.49 | 14.82 / 29.78 | 46.76 / 60.23 |
| Llama-3.2-3B | ours | 7.95 / 22.34 | 6.50 / 23.61 | 2.60 / 12.07 | 20.49 / 34.41 | 36.66 / 45.19 |
| | paper | 6.02 / 17.62 | 7.93 / 27.97 | 5.38 / 13.00 | 16.89 / 28.55 | 35.48 / 42.25 |

![ROUGE scores, our reproduction and the paper](../plots/locomo/reproduction/table5/table5_ours_vs_paper.png)

**Figure A1. ROUGE-2 and ROUGE-L, our runs and the paper.**

**Table A3. METEOR / SBERT similarity.**

| Model | | MultiHop | Temporal | OpenDom | SingleHop | Advers |
|---|---|---|---|---|---|---|
| Qwen2.5-1.5B | ours | 9.72 / 42.35 | 10.13 / 55.66 | 6.49 / 39.17 | 24.77 / 43.80 | 54.33 / 64.53 |
| | paper | 9.49 / 43.49 | 11.92 / 61.65 | 9.11 / 42.58 | 19.69 / 41.93 | 40.64 / 52.44 |
| Qwen2.5-3B | ours | 10.86 / 47.01 | 10.38 / 61.63 | 6.73 / 38.37 | 25.09 / 46.14 | 33.12 / 39.29 |
| | paper | 6.25 / 33.72 | 14.04 / 62.54 | 6.56 / 30.60 | 15.98 / 33.98 | 27.36 / 33.72 |
| Llama-3.2-1B | ours | 9.55 / 41.12 | 4.39 / 46.53 | 6.20 / 39.14 | 20.20 / 43.22 | 34.38 / 46.00 |
| | paper | 9.01 / 45.16 | 7.50 / 54.79 | 8.30 / 43.42 | 22.46 / 47.07 | 53.72 / 68.00 |
| Llama-3.2-3B | ours | 10.29 / 45.25 | 9.56 / 51.57 | 5.91 / 35.34 | 21.53 / 46.60 | 39.41 / 48.35 |
| | paper | 9.74 / 39.32 | 13.19 / 59.70 | 8.09 / 32.27 | 24.30 / 42.86 | 39.74 / 46.76 |

![METEOR and SBERT scores, our reproduction and the paper](../plots/locomo/reproduction/table6/table6_ours_vs_paper.png)

**Figure A2. METEOR and SBERT similarity, our runs and the paper.**

Llama-3.2-1B is below the paper on SBERT in every category, by about 4 points on MultiHop, OpenDom and SingleHop, 8 on Temporal and 22 on Adversarial. For Llama-3.2-3B, the metrics disagree on SingleHop: F1 and SBERT are above the paper, and METEOR is below.

## Appendix B. Other metrics of the graph algorithm

**Table B1. Average without Adversarial questions, A-Mem -> graph algorithm with 10 notes (test set, first run).**

| Model | ROUGE-2 | ROUGE-L | METEOR | SBERT |
|---|---|---|---|---|
| Llama-3.2-1B | 8.3 -> 14.9 (+6.6 ±1.9) | 20.7 -> 29.7 (+9.0 ±2.5) | 12.9 -> 19.2 (+6.3 ±1.9) | 42.4 -> 49.4 (+7.0 ±2.1) |
| Llama-3.2-3B | 14.1 -> 21.3 (+7.1 ±2.3) | 27.5 -> 38.1 (+10.5 ±2.6) | 14.8 -> 21.9 (+7.1 ±2.0) | 45.8 -> 55.1 (+9.2 ±2.2) |
| Qwen2.5-1.5B | 9.5 -> 15.4 (+5.9 ±1.9) | 23.9 -> 31.4 (+7.5 ±2.2) | 17.3 -> 24.5 (+7.2 ±1.9) | 45.8 -> 51.9 (+6.1 ±1.9) |

**Table B2. F1 change from A-Mem on LoCoMo with 95% margins, Llama-3.2-1B.** "5-9" is the test set and "all" is all 10 conversations.

| Version, conversations | MultiHop | Temporal | OpenDom | SingleHop | Advers | Average without Advers |
|---|---|---|---|---|---|---|
| Graph algorithm, 10 notes, 5-9 | +0.5 ±4.4 | +6.1 ±5.2 | -6.3 ±9.6 | +14.5 ±3.5 | +4.8 ±6.7 | **+8.9 ±2.5** |
| Graph algorithm, 10 notes, all | +3.1 ±3.0 | +3.7 ±3.6 | -3.2 ±5.3 | +13.6 ±2.4 | +8.1 ±4.3 | **+8.6 ±1.7** |
| Graph algorithm, 20 notes, 5-9 | +1.9 ±3.6 | +8.3 ±5.2 | -3.3 ±7.0 | +15.7 ±3.4 | +1.7 ±6.9 | **+10.4 ±2.3** |
| Graph algorithm, 20 notes, all | +3.5 ±2.8 | +6.1 ±3.6 | -1.3 ±4.1 | +13.7 ±2.3 | +5.4 ±4.3 | **+9.3 ±1.6** |
| Cut to 10 notes, all | +0.0 ±2.6 | -1.1 ±2.9 | -1.1 ±4.0 | +0.0 ±1.9 | +0.8 ±4.3 | -0.3 ±1.3 |
