# Report context: A-Mem reproduction

Notes for writing the report: what we ran, what we found, whether the gaps are normal, and what we
can and cannot claim. Scores are percentages; differences are ours minus the paper, in points.

## 1. Main message

> We reproduced the A-Mem rows of Table 1 for four of the paper's six models. Outside the Adversarial
> category, 14 of 16 F1 scores are within about 5 points of the paper. The two exceptions are both
> Qwen2.5-3B, where our scores are higher. Adversarial scores differ by up to 18 points, but that metric
> rewards the wrong answer and depends heavily on how the question is presented.

## 2. What we ran

| | |
|---|---|
| Code | Authors' code, unmodified (`a_mem/`), robust plain-text version |
| Data | LoCoMo-10: 10 conversations, 1,986 questions, 5 categories |
| Models | Qwen2.5-1.5B, Qwen2.5-3B, Llama-3.2-1B, Llama-3.2-3B (Instruct) |
| Retrieval | k=10, except k=50 for Qwen2.5-3B OpenDom and k=20 for Llama-3.2-3B Temporal (paper's Table 8) |
| Context limit | 8,192 tokens; 32,768 for Qwen2.5-3B at k=50 and for Llama-3.2-3B |
| Setup | vLLM 0.34.0 on one NVIDIA A2 16 GB; temperature 0.7 (0.5 for Adversarial) |
| Repeats | One run per setting |
| Not run | GPT-4o-mini, GPT-4o, and all baselines |

Full settings: `experiments/configs/table1.yaml`, `table5.yaml` and `table6.yaml`.

## 3. Results

### Table 1: F1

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

\* From a rerun. The first k=50 predictions were lost (F1 was 9.28), so we rebuilt the memories and answered
only the 96 OpenDom questions, all without failures. The other four Qwen2.5-3B scores come from the first run,
so this row combines two sets of memories.

BLEU-1 is in `results/reproduction/tables/table1_amem.csv`. Figure: `plots/locomo/reproduction/table1/table1_ours_vs_paper.png`.
All four models are shown.

**Llama-3.2-3B run.** Five conversations were evaluated at the same time (about 10.5 hours in total), while the
other Table 1 models ran one at a time. This changes the runtime, not the method. All 1,986 questions were
answered at k=10. While building memory, 6 of 5,882 messages were stored without evolution after repeated
timeouts, and 80 invalid link numbers were ignored. At k=20 one SingleHop answer timed out; Table 1 does not
use it.

### Table 5: ROUGE-2 / ROUGE-L

These are the **same answers scored with other metrics**, so they check whether the findings depend on
the metric. They are not independent evidence. The pattern is broadly the same as in Table 1.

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

Figure: `plots/locomo/reproduction/table5/table5_ours_vs_paper.png` (all four models).

### Table 6: METEOR / SBERT similarity

Again the **same answers scored with other metrics**, not independent evidence. METEOR also matches word
stems and synonyms. SBERT compares meaning, so it can credit a correct answer that is worded differently.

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

- As in Table 1, Adversarial is the largest gap for Qwen2.5-1.5B and Llama-3.2-1B, and Qwen2.5-3B is well
  above the paper on MultiHop and SingleHop.
- Llama-3.2-1B is below the paper on SBERT in every category: about 4 points on MultiHop, OpenDom and
  SingleHop, 8 on Temporal and 22 on Adversarial.
- Llama-3.2-3B is close to the paper on Adversarial (-0.3 METEOR, +1.6 SBERT). Its largest gap here is
  Temporal SBERT (-8.1). On SingleHop the metrics disagree: F1 and SBERT are above the paper, METEOR is below.
- **SBERT is not accuracy.** A wrong answer on the same topic, such as a wrong date, can still score well.

Figure: `plots/locomo/reproduction/table6/table6_ours_vs_paper.png` (all four models).

### Table 3: ablation (F1)

Does A-Mem need link generation (LG) and memory evolution (ME)? We tested this on Qwen2.5-1.5B, k=10. The
paper ran this ablation on GPT-4o-mini, so we test the same claim on another model. This is not a
reproduction of the paper's numbers. All 10 conversations, 1,986 questions, three rounds. Round 1 is the
Table 1 run plus a first run without LG and ME; the version without ME was run in rounds 2 and 3.

Average F1 over the rounds, with the lowest and highest round in brackets:

| | MultiHop | Temporal | OpenDom | SingleHop | Advers |
|---|---|---|---|---|---|
| Full A-Mem (3 runs) | 18.03 (17.43-18.69) | 23.87 (23.73-24.13) | 14.01 (11.76-16.93) | 25.79 (25.26-26.53) | 60.16 (58.92-60.86) |
| Without ME (2 runs) | 17.23 (16.41-18.04) | 22.67 (22.10-23.24) | 14.13 (13.94-14.32) | 26.29 (25.86-26.72) | 59.20 (58.31-60.08) |
| Without LG and ME (3 runs) | 16.55 (15.78-17.43) | 25.95 (25.53-26.63) | 13.63 (12.38-15.89) | 25.75 (25.41-26.22) | 61.46 (60.70-62.18) |

Figure: `plots/locomo/reproduction/table3/table3_ablation.png`, next to the paper's GPT-4o-mini results. The dots are single rounds.

Change from full A-Mem, averaged over the same rounds, with 95% margin:

| | MultiHop | Temporal | OpenDom | SingleHop | Advers | All non-Advers |
|---|---|---|---|---|---|---|
| Without ME (rounds 2-3) | -1.1 ±2.0 | -1.3 ±2.2 | -1.0 ±2.8 | +0.9 ±1.4 | -1.6 ±2.9 | -0.1 ±1.0 |
| Without LG and ME (rounds 1-3) | -1.5 ±1.5 | +2.1 ±2.0 | -0.4 ±2.2 | -0.0 ±1.2 | +1.3 ±2.5 | +0.1 ±0.8 |
| Paper, without ME (GPT-4o-mini) | -5.7 | -14.6 | -2.0 | -5.5 | -5.9 | |
| Paper, without LG and ME | -17.4 | -21.3 | -4.4 | -31.4 | -34.7 | |

- **Overall there is no measurable difference**, and the margin is small enough to rule out drops as large as
  the paper's for this model.
- **Two small patterns, both at the edge of their margin.** Without LG and ME, MultiHop was lower and Temporal
  was higher in all three rounds, by about 2 points on average. With this many comparisons, one or two
  borderline results can appear by chance, so call them hints, not findings.
- **Repeating the same version also changes the scores.** Full A-Mem's OpenDom score ranged from 11.76 to
  16.93 with nothing changed. The other categories moved by 0.4 to 1.9 points. The margins cover the choice
  of questions; two or three rounds are too few to estimate run-to-run variation precisely.
- **What was removed.** Without ME, notes are linked but older notes are never rewritten. Without LG and ME,
  notes are also not linked, which leaves something close to normal RAG: top-k search over single messages
  with added keywords. Full A-Mem also returns the notes linked to each result.
- **Evolution damages many notes with this model.** In rounds 2 and 3, 2,969 and 3,047 of 5,882 notes (50% and 52%) ended with the
  prompt's example text, "updated context sentence", as their context. This never happened without ME. It is a
  possible reason why evolution shows no benefit here, not a proven one. See `docs/placeholder-context-issue.md`.
- **The parser bug is not the cause.** The code can misread a "no evolution" reply, but this happened in 0 of
  1,000 test decisions. See `docs/evolution-misread-check.md`.
- **Checks.** All versions answered the same questions. One answer failed (without ME, round 2) because its
  prompt exceeded 8,192 tokens; it is scored 0. BLEU-1 is in `results/reproduction/tables/table3_ablation.csv`.

**Why might GPT-4o-mini benefit when Qwen2.5-1.5B does not?** None of these explanations is tested.

- **Quality of the links and rewrites.** Both steps depend on the model's own judgement. Qwen2.5-1.5B replaced
  the context of half the notes with example text, and only 47% of its notes ended up with a link (round 2).
  A larger model probably follows these prompts better.
- **Ability to use the extra notes.** Linked notes make the prompt longer. A small model may not find the useful
  part, so even good links may not change its answer.
- **Different amount of retrieval.** The paper uses k=40 or 50 for GPT-4o-mini in Table 1, and we use k=10.
  Each result also brings its linked notes, so links add far more text at a high k.
- **The paper's version without LG and ME is unusually low.** It scores 9.65 on MultiHop and 13.28 on SingleHop
  with GPT-4o-mini. Our much smaller model scores 16.55 and 25.75 without LG and ME. Part of the paper's large
  gain may therefore come from a weak starting point, for example a different way of removing the modules.
  We cannot check this, because the authors' ablation code is not in the repository we used.

| F1 without LG and ME | MultiHop | SingleHop |
|---|---|---|
| GPT-4o-mini (paper) | 9.65 | 13.28 |
| Qwen2.5-1.5B (ours, 3 runs) | 16.55 | 25.75 |

To separate these causes, run the same ablation on a larger model with the same code and the same k.
Llama-3.2-3B is a good candidate: none of its notes contain the example text, and 5,856 of 5,882 have a link.

**Parallel runs.** For the ablation, five conversations were evaluated at the same time, while the Table 1
run of this model did one at a time. Each conversation has its own memory, and messages inside a conversation are still
processed in order, so this changes the runtime and not the method. **Do not compare the runtimes** of the two
as an effect of the ablation: much of the difference comes from running in parallel.

## 4. Findings

1. **Most scores reproduce approximately.** Outside Adversarial, 14 of 16 F1 scores are within about
   5 points. Qwen2.5-1.5B MultiHop and Temporal, and Llama-3.2-1B MultiHop and SingleHop, are within 1.
2. **Qwen2.5-3B does better than reported** on MultiHop (+8.5) and SingleHop (+13.5). In the paper, the
   3B model scores below the 1.5B model on both. In our runs it scores above it.
   Llama-3.2-3B is also above the paper on these two categories, by a smaller amount (+3.8 each).
3. **The paper's advantage over its baselines mostly holds.** On MultiHop, Temporal and SingleHop, our
   scores beat every baseline the paper reports for all four models. On OpenDom that is true only for
   the two 3B models. We did not rerun the baselines, so this compares our runs with the paper's numbers.
4. **The Adversarial score measures being misled, not answer quality** (section 6).
5. **The main gaps appear under all six metrics** (F1, BLEU-1, ROUGE-2, ROUGE-L, METEOR, SBERT).
   Adversarial is always the largest gap for Qwen2.5-1.5B and Llama-3.2-1B, and is within 3 points of the
   paper for Llama-3.2-3B. For Qwen2.5-3B, SingleHop is
   the largest under every metric except SBERT, where MultiHop is slightly larger.
6. **k=50 needs a large context window.** With 8,192 tokens, 1,900 of 1,986 answers came back empty and
   scored near zero without the run stopping. Retrieved context averaged about 11,700 tokens. We reran
   with 32,768. Check `llm_failures` before trusting any result file.
7. **Removing evolution, or linking and evolution, made no measurable overall difference on Qwen2.5-1.5B**
   (-0.1 ±1.0 and +0.1 ±0.8 F1 points outside Adversarial, over two and three rounds), while the paper
   reports large drops for GPT-4o-mini.
8. **Evolution often overwrites good contexts with example text.** With Qwen2.5-1.5B and the authors'
   unmodified code, half of the notes lost their real context this way. Qwen2.5-3B has it too, in 29% of its notes (1,679 of 5,882, k=50 rerun).
   **Llama-3.2-3B did not have
   this problem** (0 of 5,882 notes), so it depends on the model. We could not check Llama-3.2-1B.

## 5. Are the gaps normal?

**Mostly yes, with two exceptions that should be discussed openly.**

| Gap | Size (F1) | Normal? | Why |
|---|---|---|---|
| Most non-Adversarial scores | 0 to 5 | Plausible | Random sampling, one run, small test sets, newer software |
| OpenDom, Qwen2.5-1.5B and Llama-3.2-1B | about -5 | Plausible | Only 96 questions, so our own margin is about ±4 |
| Adversarial | +2.5 to +13, and -18 | Large, but this metric is unstable | Close to a two-way choice, and order matters |
| Llama-3.2-3B MultiHop and SingleHop | +3.8 each | Somewhat more than question sampling | Question margins are ±3.1 and ±2.4; run-to-run variation not measured |
| Qwen2.5-3B MultiHop and SingleHop | +8.5 and +13.5 | **Too large for question sampling alone** | Cause unknown |

The 95% margin from the set of questions is about ±2 to 3.5 points for MultiHop, Temporal and SingleHop,
±4 to 5 for OpenDom, and ±4 for Adversarial. It does **not** include all variation between full runs.
We measured that only for Qwen2.5-1.5B: over three runs, OpenDom varied by 5.2 points and the other
categories by at most 1.9. Several smaller gaps, such as Temporal for Llama-3.2-1B (-4.4), also exceed it, so
do not write that they are "within noise".

Possible causes, none of them tested:

- Memories and answers are both generated with random sampling, so each run differs.
- The authors' current code may not be the version behind the paper's numbers.
- We used a newer vLLM with a different engine and attention backend.

## 6. Explaining the Adversarial category

These questions have no valid answer in the conversation, usually because they name the wrong person.
The model chooses between a trap answer and "Not mentioned in the conversation", which is correct.

**Example.** Caroline says her necklace "stands for love, faith and strength".

- Question: "What does **Melanie's** necklace symbolize?"
- Trap: "love, faith, and strength" (Qwen2.5-1.5B). The paper's scoring gives **100**.
- Refusal: "Not mentioned in the conversation" (Llama-3.2-1B). The paper's scoring gives **0**.

What the models did on the 446 questions:

| Model | Picked trap | Refused (correct) | Repeated both | Other | F1, paper scoring | F1, against refusal |
|---|---|---|---|---|---|---|
| Qwen2.5-1.5B | 48% | 28% | 13% | 10% | 58.9 | 38.8 |
| Qwen2.5-3B | 25% | 62% | 11% | 1% | 33.4 | 70.0 |
| Llama-3.2-1B | 33% | 45% | 12% | 10% | 40.6 | 54.4 |
| Llama-3.2-3B | 40% | 53% | 4% | 2% | 44.6 | 57.2 |

- **The ranking flips.** Qwen2.5-3B refuses most often, yet has the lowest score under the paper's scoring.
- **Option order matters for two of the four models.** Llama-3.2-1B scores 50.1 with the trap listed first and 31.8 with it second.
  Qwen2.5-3B goes the other way (26.0 and 40.4). Qwen2.5-1.5B (60.1 and 57.9) and
  Llama-3.2-3B (44.9 and 44.3) barely change.

Figure: `plots/locomo/reproduction/advers_protocol/advers_protocol.png`.

## 7. Limits to state in the report

- Four of six models, no baselines rerun. One run each, except Qwen2.5-1.5B, which was repeated for the ablation.
- We cannot say what caused the gaps without the authors' predictions.
- The Qwen2.5-3B OpenDom score comes from a rerun with newly built memories, not from the run behind its other
  four scores.
- The paper's Token Length and Average Ranking columns are not reproduced for Table 1. Token counts were not
  recorded, and ranking needs the baselines. Section 9 reports both for the extension, among our own versions.
- Llama-3.2-3B ran with a larger context limit than the other models at k=10 (32,768 instead of 8,192 tokens),
  so prompts that were too long for the others could still be answered.
- The ablation covers one small model, with three runs per version (two for the version without ME). That is
  still few for estimating run-to-run variation.

| Do not write | Write instead |
|---|---|
| "We reproduced Table 1" | "We reproduced the A-Mem rows for four of six models" |
| "Our Adversarial score improves on the paper" | "Our model was misled more often than in the paper's run" |
| "The differences are due to randomness" | "Randomness may contribute; we measured it only for Qwen2.5-1.5B, with three runs" |
| "Tables 5 and 6 confirm the results" | "The same answers show a similar pattern under other metrics" |
| "Linking and evolution do not work" | "We measured no benefit from them on Qwen2.5-1.5B" |
| "Without them, A-Mem is 20 times faster" | "Memory building needs about a quarter of the model calls" |

## 8. Suggested report structure

1. **Introduction:** what A-Mem is and what we set out to reproduce.
2. **Method in brief:** note construction, link generation, memory evolution, retrieval.
3. **Setup:** section 2, including what was not run.
4. **Results:** Table 1 and its figure, findings 1 to 3, then the ablation (Table 3).
5. **Extension:** section 9: method, results, and the Adversarial drawback.
6. **Discussion:** the Qwen2.5-3B gap, the Adversarial scoring with the necklace example, and the k=50 failure.
7. **Limitations:** section 7 and the limits in section 9.
8. **Conclusion.**
9. **Appendix:** Tables 5 and 6 with their figures, and the full settings.

### Text to adapt

> **Results.** Outside the Adversarial category, 14 of 16 F1 scores fall within about 5 points of the
> published values. The exceptions are MultiHop (+8.5) and SingleHop (+13.5) for Qwen2.5-3B, where our run
> scores higher. These gaps are too large to come from question sampling alone, and we could not identify
> their cause.

> **Adversarial category.** Following the paper, answers are scored against the incorrect trap option, so a
> higher score means the model was misled more often. The score is sensitive to presentation: Llama-3.2-1B
> obtains 50.1 F1 when the trap is listed first and 31.8 when it is listed second. We therefore read these
> gaps as differences in refusal behaviour, not in memory quality.

> **Limitations.** Each Table 1 result comes from a single run with sampling enabled, so we cannot separate
> run-to-run variation from systematic differences. We covered four of the six models and did not rerun
> the baselines.

> **Ablation.** On Qwen2.5-1.5B, removing memory evolution (-0.1 ±1.0 F1 points over all non-Adversarial
> questions, two runs), or both link generation and evolution (+0.1 ±0.8, three runs), did not measurably
> change the overall score. We therefore did not observe the large drops the paper reports for GPT-4o-mini. One
> possible reason is that the small model often copied the prompt's example text during evolution: about half of the
> notes ended with "updated context sentence" as their context. We did not test whether this lowers the scores.
> The effect may depend on the model, so our result does not contradict the paper's.
> Conversations were evaluated in parallel to reduce runtime. Each has an independent memory, so this does not
> affect the method.

## 9. Extension: graph retrieval

This is our own addition, not part of the reproduction. We changed **only the search used to answer questions**.
Creating, linking and evolving notes stay the same, and all versions answer from the same memories.

### Main message

> The tuned graph retrieval beats A-Mem on all three models tested, by 6 to 10 F1 points on average without
> Adversarial (mean of two runs, conversations not used for tuning), with prompts 1.8 to 3.4 times shorter.
> The model is misled more often on Adversarial questions.

> With the same settings, it also beats A-Mem on a second benchmark, EverMemBench (Llama-3.2-3B, a subset): +7.1 ±6.8
> F1 on written answers and +7.5 ±5.4 points of accuracy on multiple choice, with prompts about 3 times shorter.

The details below are for Llama-3.2-1B. "Results on three models" covers the others, and "Second benchmark: EverMemBench" the
second benchmark.

> With Llama-3.2-1B, the tuned graph retrieval raises the average non-Adversarial F1 from 20.5 to 29.1 and uses
> 47% fewer prompt tokens than A-Mem. The average improves in all 10 conversations. The gain is largest in
> SingleHop, there is none in OpenDom, and the model is misled more often on Adversarial questions.

### Method

1. Compare every note with the search text, by meaning (embeddings) and by words (BM25). Rescale both scores
   to 0-1 and add them: `S(n) = minmax(embedding) + minmax(BM25)`.
2. Start from the 3 best notes, with weights proportional to `S(n)^4`.
3. Spread the score over a graph with Personalized PageRank (NetworkX, restart probability 0.4). Connection
   weights are 1 between neighbouring messages of the same session, 0.5 between messages 2 apart, and 0.1 for
   A-Mem's links.
4. `final(n) = 0.4 * minmax(S) + 0.6 * minmax(PageRank)`. Give the top 10 (or 20) notes to the model.

| | A-Mem | First design | Tuned |
|---|---|---|---|
| Search text | generated keywords | generated keywords | question + generated keywords |
| Search | embeddings | embeddings + BM25, combined by rank | embeddings + BM25 with word stems, combined by score |
| Graph | adds the linked notes of each result | PageRank over A-Mem's links | PageRank over neighbouring messages, plus weak A-Mem links |
| Notes shown | about 17 | 10 | 10 or 20 |

"First design" is `docs/implement-graph-retrieval.md` as written. "Cut to 10 notes" below is A-Mem without the
linked notes; it checks whether a shorter context alone explains the gain.

### How the settings were chosen: development set and test set

| | Conversations | Questions | Used for |
|---|---|---|---|
| Development set | 0-4 | 999 | choosing the settings |
| **Test set** | 5-9 | 987 | **main results** |

- **What we tuned:** the settings of the search only: the search text, how the two scores are combined, the number of starting
  notes and their weights, the restart probability, the weights of the graph connections, and the balance between
  search and PageRank. Values: `experiments/configs/graph_retrieval.yaml`.
- **How:** we compared several settings by the share of evidence messages found on the development set, and kept the best.
  No answers were generated for this. We used the memories of three models (Llama-3.2-3B, Qwen2.5-3B, Qwen2.5-1.5B), and
  the same settings are used for all models.
- **What was not tuned:** A-Mem, which uses the paper's usual k=10. It might also improve with tuning; we did not test this.
- **EverMemBench** was not used for tuning at all.

The gain is similar on the test set and on all 10 conversations, so it does not come from tuning on the test questions.
Average F1 without Advers, A-Mem -> tuned graph with 10 notes, run 1:

| Model | Test set (5-9) | All 10 conversations |
|---|---|---|
| Llama-3.2-1B | 20.5 -> 29.3 (+8.9 ±2.5) | 20.5 -> 29.1 (+8.6 ±1.7) |
| Llama-3.2-3B | 25.7 -> 35.5 (+9.8 ±2.5) | 26.0 -> 35.8 (+9.7 ±1.7) |
| Qwen2.5-1.5B | 23.4 -> 30.9 (+7.5 ±2.3) | 22.6 -> 30.4 (+7.8 ±1.5) |

### Results: all 10 conversations, 1,986 questions (F1 / BLEU-1)

| Version | MultiHop | Temporal | OpenDom | SingleHop | Advers | Average without Advers | Ranking | Tokens |
|---|---|---|---|---|---|---|---|---|
| A-Mem (our reproduction) | 16.7 / 13.0 | 12.3 / 7.9 | 14.8 / 12.0 | 25.6 / 18.2 | 37.5 / 30.1 | 20.5 / 14.7 | 3.6 / 3.8 | 2,687 |
| A-Mem, cut to 10 notes | 16.7 / 13.6 | 11.1 / 7.1 | 13.7 / 11.5 | 25.6 / 18.3 | 38.3 / 31.4 | 20.2 / 14.7 | 3.4 / 3.6 | 1,467 |
| Graph, first design | 16.5 / 12.8 | 10.7 / 6.4 | 10.5 / 9.6 | 27.9 / 19.8 | 39.5 / 31.6 | 21.2 / 15.1 | 4.2 / 4.2 | 1,444 |
| **Graph, tuned, 10 notes** | 19.8 / 14.6 | 16.0 / 9.0 | 11.6 / 10.2 | 39.1 / 27.8 | 45.6 / 36.4 | **29.1 / 20.4** | 2.2 / 2.2 | **1,428** |
| Graph, tuned, 20 notes | 20.1 / 15.7 | 18.4 / 11.1 | 13.5 / 12.2 | 39.2 / 28.4 | 42.9 / 35.3 | 29.8 / 21.5 | 1.6 / 1.2 | 2,789 |

- **Advers** is scored against the trap answer, so higher means misled more often.
- **Average** is over questions, so SingleHop (841 of 1,540) has the largest influence.
- **Ranking** (F1 / BLEU-1) is the average place over the five categories, as in the paper, but among *our five
  versions*. It cannot be compared with the paper's ranking, which is among different methods.
- **Tokens** is the average length of the full answer prompt, counted with the model's tokenizer. The short call
  that generates the keywords is left out. The paper does not say exactly what it counts (it reports 1,376).
- The A-Mem row comes from a new run, so it differs slightly from our Table 1 row.

F1 change from A-Mem, with the 95% margin from the set of questions. **Conversations 5-9 are the fair test**,
because the settings were tuned on 0-4:

| Version, conversations | MultiHop | Temporal | OpenDom | SingleHop | Advers | Average without Advers |
|---|---|---|---|---|---|---|
| Tuned, 10 notes, 5-9 | +0.5 ±4.4 | +6.1 ±5.2 | -6.3 ±9.6 | +14.5 ±3.5 | +4.8 ±6.7 | **+8.9 ±2.5** |
| Tuned, 10 notes, all | +3.1 ±3.0 | +3.7 ±3.6 | -3.2 ±5.3 | +13.6 ±2.4 | +8.1 ±4.3 | **+8.6 ±1.7** |
| Tuned, 20 notes, 5-9 | +1.9 ±3.6 | +8.3 ±5.2 | -3.3 ±7.0 | +15.7 ±3.4 | +1.7 ±6.9 | **+10.4 ±2.3** |
| Tuned, 20 notes, all | +3.5 ±2.8 | +6.1 ±3.6 | -1.3 ±4.1 | +13.7 ±2.3 | +5.4 ±4.3 | **+9.3 ±1.6** |
| First design, all | -0.2 ±2.4 | -1.5 ±2.9 | -4.3 ±4.4 | +2.4 ±2.0 | +2.0 ±4.2 | +0.7 ±1.4 |
| Cut to 10 notes, all | +0.0 ±2.6 | -1.1 ±2.9 | -1.1 ±4.0 | +0.0 ±1.9 | +0.8 ±4.3 | -0.3 ±1.3 |

Evidence found: the share of the messages marked by LoCoMo as holding the answer that the search shows to the
model (all 10 conversations, without Advers):

| Version | MultiHop | Temporal | OpenDom | SingleHop | All | Notes shown |
|---|---|---|---|---|---|---|
| A-Mem | 30% | 50% | 32% | 45% | 43% | 17 |
| A-Mem, cut to 10 notes | 24% | 46% | 27% | 42% | 39% | 10 |
| A-Mem, searching with question + keywords | 35% | 60% | 29% | 54% | 50% | 17 |
| Graph, first design | 27% | 54% | 29% | 49% | 45% | 10 |
| **Graph, tuned, 10 notes** | 43% | 77% | 41% | 84% | **72%** | 10 |
| Graph, tuned, 20 notes | 57% | 84% | 51% | 90% | 80% | 20 |

Figures: `plots/locomo/extension/table1/scores_llama3.2-1b_all.png` (main result) and `change_llama3.2-1b_all.png` (evidence
found, and F1 change with margins). The same names without `_all` show conversations 5-9.

### Results on three models

The settings are the same for all models. **Conversations 5-9 only** (the fair test, 987 questions). Average F1 without
Advers, tuned graph with 10 notes against A-Mem:

| Model | A-Mem | Tuned graph | Gain, run 1 | Gain, run 2 | Mean gain | Tokens |
|---|---|---|---|---|---|---|
| Llama-3.2-1B | 20.5 | 29.3 | +8.9 ±2.5 | +7.7 | **+8.3** | 2,656 -> 1,444 |
| Llama-3.2-3B | 25.7 | 35.5 | +9.8 ±2.5 | +9.2 | **+9.5** | 5,253 -> 1,530 |
| Qwen2.5-1.5B | 23.4 | 30.9 | +7.5 ±2.3 | +5.0 | **+6.3** | 2,840 -> 1,218 |

The two score columns are run 1. The margin covers the choice of questions. Run 2 repeats the answers with the same memories.

F1 change by category, run 1, tuned graph with 10 notes:

| Model | MultiHop | Temporal | OpenDom | SingleHop | Advers (higher = misled more) |
|---|---|---|---|---|---|
| Llama-3.2-1B | +0.5 ±4.4 | +6.1 ±5.2 | -6.3 ±9.6 | +14.5 ±3.5 | +4.8 ±6.7 |
| Llama-3.2-3B | +1.3 ±4.5 | +4.6 ±4.3 | +1.4 ±7.6 | +15.6 ±3.9 | +21.2 ±6.7 |
| Qwen2.5-1.5B | -0.4 ±3.7 | +4.9 ±4.8 | +1.7 ±8.1 | +11.9 ±3.3 | +14.1 ±6.1 |

- **The average improves in all 10 conversations, on all three models, in both runs.**
- **SingleHop and Temporal improve on every model.** MultiHop and OpenDom show no clear change with 10 notes.
- **Advers gets clearly worse on Llama-3.2-3B and Qwen2.5-1.5B.** This is the main weakness of the extension.

The metrics of Tables 5 and 6 agree. They score the same answers, so they are not a separate experiment. Average
without Advers, conversations 5-9, A-Mem -> tuned graph with 10 notes:

| Model | ROUGE-2 | ROUGE-L | METEOR | SBERT |
|---|---|---|---|---|
| Llama-3.2-1B | 8.3 -> 14.9 (+6.6 ±1.9) | 20.7 -> 29.7 (+9.0 ±2.5) | 12.9 -> 19.2 (+6.3 ±1.9) | 42.4 -> 49.4 (+7.0 ±2.1) |
| Llama-3.2-3B | 14.1 -> 21.3 (+7.1 ±2.3) | 27.5 -> 38.1 (+10.5 ±2.6) | 14.8 -> 21.9 (+7.1 ±2.0) | 45.8 -> 55.1 (+9.2 ±2.2) |
| Qwen2.5-1.5B | 9.5 -> 15.4 (+5.9 ±1.9) | 23.9 -> 31.4 (+7.5 ±2.2) | 17.3 -> 24.5 (+7.2 ±1.9) | 45.8 -> 51.9 (+6.1 ±1.9) |

All 12 gains are above their 95% margins. As with F1, the gain comes mainly from SingleHop, and Advers goes up too.
Figures: `plots/locomo/extension/table5/` (ROUGE) and `table6/` (METEOR, SBERT), with `scores_<model>.png` and
`change_<model>.png` in each.

**10 or 20 notes?** No clear difference. Average F1 without Advers, conversations 5-9, run 1 / run 2:

| Model | 10 notes | 20 notes | 20 minus 10, mean of both runs |
|---|---|---|---|
| Llama-3.2-1B | 29.3 / 29.6 | 30.9 / 29.4 | +0.7 ±1.6 |
| Llama-3.2-3B | 35.5 / 35.6 | 35.3 / 35.4 | -0.2 ±1.5 |
| Qwen2.5-1.5B | 30.9 / 29.4 | 31.6 / 30.9 | +1.1 ±1.4 |

We recommend 10 notes, because the prompts are about half as long.

**Reading the figures.** `scores_<model>.png` shows the scores only. To judge a difference, use `change_<model>.png`,
which shows the change from A-Mem with its 95% margin.

### Ablation: what each part brings

The full method is the tuned graph with 10 notes. Each version removes one part; the other settings are not tuned
again. Conversations 5-9, without Advers. Change from the full method (run 1), with the 95% margin:

| Removed part | F1, Llama-1B | F1, Llama-3B | F1, Qwen-1.5B | Evidence found (1B / 3B / Qwen) |
|---|---|---|---|---|
| nothing (full method) | 29.3 | 35.5 | 30.9 | 71% / 72% / 72% |
| graph (PageRank) | -2.6 ±2.2 | -3.6 ±2.1 | -2.6 ±1.8 | 64% / 65% / 66% |
| BM25 | -6.8 ±2.4 | -6.8 ±2.5 | -6.3 ±2.1 | 51% / 55% / 49% |
| question in the search text | -7.5 ±2.3 | -6.1 ±2.1 | -4.2 ±1.9 | 52% / 52% / 53% |
| *A-Mem, for comparison* | -8.9 ±2.5 | -9.8 ±2.5 | -7.5 ±2.3 | 42% / 47% / 46% |

- **Every part helps, on all three models.** BM25 and the question matter more than the graph. The parts work together,
  so the drops cannot be added up.
- **The graph brings about a quarter to a third of the gain over A-Mem**, and this comes from SingleHop (-4.5 to -5.8
  points without it). In a second run, its gain was smaller but still positive on all three models: +2.1 (Llama-1B),
  +2.1 (Llama-3B) and +0.4 (Qwen), against +2.6, +3.6 and +2.6 in run 1.
- **The graph is not what makes Advers worse.** Without it, Advers changes by -3.1 to +0.4 points, within the margins. On
  Llama-3B and Qwen, removing BM25 or the question lowers it by 9 to 15 points: the better search finds the trap message.
- **A-Mem's links add nothing measurable.** Without them, evidence found changes by 0.3 points or less. The graph works
  through neighbouring messages. This was tested on evidence found only, not on F1.
- Limit: only the version without the graph has two runs. Over both runs, the graph adds +2.4 ±1.6, +2.9 ±1.6 and
  +1.5 ±1.4 points, so the result holds, but it is narrow for Qwen. Table: `graph_two_rounds.csv`.

Figure: `plots/locomo/extension/table3/ablation.png` (run 1).

Suggested name: "hybrid retrieval with a graph over neighbouring messages". "Graph retrieval" alone gives the graph
too much credit.

### Second benchmark: EverMemBench

LoCoMo is a chat between two people. EverMemBench (arXiv 2602.01313) is a set of company group chats with many people,
so it tests whether the method works on other data. **Nothing was tuned on it**: the settings are those of LoCoMo.

| | |
|---|---|
| Data | 5 projects, the first 2,500 of about 10,000 messages each |
| Questions | 432 of 2,400: those whose evidence lies in these messages. 112 written answers, 320 multiple choice |
| Model | Llama-3.2-3B, for the memories (unchanged A-Mem code) and the answers |
| Answers | The benchmark's own prompts, temperature 0, one run; same memories and search keywords for all versions |
| Scores | Written: F1, as on LoCoMo. Multiple choice: accuracy (four options) |

| | A-Mem | Ours, without the graph | Ours, with the graph | Gain of ours with the graph over A-Mem |
|---|---|---|---|---|
| Written answers, F1 | 32.2 | 37.8 | **39.3** | **+7.1 ±6.8** |
| Multiple choice, accuracy | 37.5 | 42.2 | **45.0** | **+7.5 ±5.4** |
| Evidence found | 15.1% | 16.2% | **18.8%** | +3.7 ±1.3 |
| Prompt tokens | 7,780 | 2,681 | **2,662** | 2.9 times shorter |

"Ours, with the graph" is the tuned graph with 10 notes. Always choosing the most frequent letter (D) would give 31.2%,
so all versions are above that. Evidence found is much lower than on LoCoMo, mainly because 417 of the 432 questions
have more evidence messages (median 23) than the 10 notes we show, so 100% is out of reach.

By question type (number of questions), A-Mem against ours with the graph:

| Written, F1 | A-Mem | Ours | Change |
|---|---|---|---|
| One fact (55) | 54.2 | 68.0 | +13.8 ±13.0 |
| Several facts (15) | 2.6 | 3.1 | +0.5 ±2.8 |
| Duration (42) | 14.0 | 14.7 | +0.7 ±5.7 |

| Multiple choice, accuracy | A-Mem | Ours | Change |
|---|---|---|---|
| Constraint (74) | 51.4 | 68.9 | +17.6 ±12.1 |
| Role (48) | 41.7 | 58.3 | +16.7 ±13.5 |
| Update (30) | 53.3 | 63.3 | +10.0 ±17.2 |
| Proactivity (87) | 23.0 | 27.6 | +4.6 ±9.0 |
| Style (36) | 27.8 | 30.6 | +2.8 ±16.5 |
| Skill (45) | 35.6 | 24.4 | -11.1 ±14.2 |

- **The method carries over to a second benchmark without new tuning.** Both gains are above their margins, but the
  one on written answers only just. On each of the two, ours scores higher in 4 of the 5 projects.
- **The graph finds more evidence, but its effect on the answers is not proven here.** Compared with our search without
  it, it adds +2.7 ±0.6 points of evidence found, +1.5 ±3.3 F1 and +2.8 ±3.6 points of accuracy.
- **The gain is uneven.** It is clear for single facts, constraints and roles. Skill goes down, within the margin.
- **Shorter prompts may explain part of the gain.** For constraints and roles, ours finds almost no more evidence than
  A-Mem (+0.8 ±2.7 and 0.0 ±2.8 points) but scores much higher. We did not test this.
- **Hard questions stay hard.** Several facts and durations score low in every version.

Limits: one model, one run, and a quarter of the messages. With fewer messages there is less to search through, so the
full benchmark is harder. Our scores cannot be compared with the EverMemBench paper: we use F1 instead of its AI judge for
written answers, and only a subset of the questions. The benchmark has no Adversarial questions, so it says nothing about
that weakness.

Figures in `plots/evermem/`: `table1/change_llama3.2-3b_n2500.png` (main figure: evidence, tokens and gains with margins)
and `table1/scores_llama3.2-3b_n2500.png` (all scores).
Table: `results/extension/tables/evermem_llama3.2-3b_n2500.csv`.

### Findings (Llama-3.2-1B)

1. **Better answers with a shorter prompt.** The 10-note version gains 8.6 points with 47% fewer tokens. Going to
   20 notes doubles the prompt for no clear gain (+0.7 ±1.5).
2. **The gain does not come from a shorter context.** A-Mem cut to 10 notes scores the same as A-Mem.
3. **It does not come from tuning on the test questions.** The gain is similar on conversations 5-9 (+8.9) and on
   all 10 (+8.6).
4. **Better search explains more than A-Mem's links do.** The first design, PageRank over A-Mem's links only, has no
   clear overall gain. The tuned version adds the question to the search text, combines scores instead of ranks,
   and connects neighbouring messages. On the tuning conversations, removing A-Mem's links costs only 0.2 to 1.1
   points of evidence found, and giving them the same weight as a neighbouring message costs 1.6 to 3.2 points
   (memories of three small models).
5. **Neighbouring messages help because of how people talk.** The question often resembles a message that *asks*,
   and the answer is in the next one. Example (conversation 5): "What type of games do Audrey's dogs like to play
   at the park?" matches Andrew's message asking just that. Audrey's reply, "Fetch and Frisbee", is only 32nd in the
   search but 5th after PageRank. A-Mem had not linked the two messages.
6. **Finding more evidence does not always give a better answer.** In OpenDom, 41% of the evidence is found instead of
   32%, but F1 does not improve. We did not test why.

### Why the Adversarial score goes up (the model is misled more often)

These questions usually change one detail of something true, often the person. A better search finds the real
message more often, and with it the trap. Example (conversation 5): "What is the name of **Andrew's** childhood
dog?" Audrey says "That one is Max, my childhood dog". A-Mem did not find this message and the model refused
correctly. The tuned graph found it and the model answered "Max".

| Version | Trap message shown to the model | Advers F1 |
|---|---|---|
| A-Mem | 44% | 37.5 |
| Graph, tuned, 10 notes | 85% | 45.6 |
| Graph, tuned, 20 notes | 91% | 42.9 |

Questions where only the tuned graph shows the trap message (196 of 446) account for 4.2 of the 8.1 points. **The
rest is not explained.** With 20 notes the message is shown even more often but the score is lower, so this is
not the only factor.

### Limits of the extension

- Three small models (1B to 3B), no large one. On LoCoMo, A-Mem, the tuned graph (10 and 20 notes)
  and the version without the graph have two runs; the other versions have one. The margins cover the choice of questions, not run-to-run variation.
- The settings were tuned on conversations 0-4, using evidence found on the memories of three other small models.
  Evidence found on conversations 5-9 was looked at twice during development, but the settings were chosen on 0-4
  only.
- For Llama-3.2-1B on conversations 5-9 alone, only SingleHop, Temporal and the average show a clear gain. MultiHop and Advers
  become clear only with all 10 conversations, and there only narrowly for MultiHop.
- The ablation covers the graph, BM25 and the question. Stemming, score fusion and the other settings were not tested one
  by one on F1.
- EverMemBench was tested with one model, one run and the first 2,500 messages of each project.
- We did not compare with other retrieval methods, or rerun the paper's baselines.
- All versions used a context limit of 32,768 tokens instead of the 8,192 of Table 1. The longest prompt had 6,287
  tokens, so this did not affect any score.

| Do not write | Write instead |
|---|---|
| "The extension improves every category" | "It improves the average, mainly through SingleHop" |
| "PageRank over A-Mem's links improves retrieval" | "A-Mem's links add little; the question text and neighbouring messages matter more" |
| "The extension scores better on Adversarial" | "The model is misled more often" |
| "Graph retrieval beats A-Mem" | "Our method beats A-Mem on LoCoMo with three small models, and on a subset of EverMemBench with one" |
| "The graph improves the answers on EverMemBench" | "The graph finds more evidence there; its effect on the answers is within the margin" |

### Text to adapt

> **Extension.** We replaced A-Mem's question-time search with a hybrid search (embeddings and BM25) followed by
> Personalized PageRank over neighbouring messages and A-Mem's links, and left memory construction unchanged. With
> Llama-3.2-1B, average non-Adversarial F1 rises from 20.5 to 29.1 over all 10 conversations, while the prompt
> shrinks from 2,687 to 1,428 tokens. On the five conversations not used for tuning, the gain is 8.9 ±2.5 points. The
> share of evidence messages found rises from 43% to 72%.

> **Settings.** We split LoCoMo into a development set (conversations 0-4) and a test set (conversations 5-9). We compared
> several settings on the development set, by the share of evidence messages found, and kept the best one. The main
> results are on the test set; the gains on all 10 conversations are similar. The same settings were used for all
> models and, without new tuning, for EverMemBench.

> **Drawback.** Better retrieval also makes the model easier to mislead. On Adversarial questions, the message
> containing the trap is shown in 85% of cases instead of 44%, and the small model often accepts it without checking
> who said it.

> **Second benchmark.** With the same settings, we tested Llama-3.2-3B on the first 2,500 messages of each EverMemBench
> project (432 questions). Our method scores 39.3 F1 against 32.2 for A-Mem on written answers (+7.1 ±6.8), and 45.0%
> against 37.5% on multiple choice (+7.5 ±5.4), with prompts about 3 times shorter. The graph finds more of the evidence
> (+2.7 ±0.6 points), but its own effect on the answers is within the margin.

Code: `extension/` (see `extension/README.md`). Settings: `experiments/configs/graph_retrieval.yaml`. Tables: `results/extension/tables/`.
