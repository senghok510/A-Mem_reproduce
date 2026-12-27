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

BLEU-1 is in `results/reproduction/tables/table1_amem.csv`. Figure: `plots/table1/table1_ours_vs_paper.png`.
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

Figure: `plots/table5/table5_ours_vs_paper.png` (all four models).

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

Figure: `plots/table6/table6_ours_vs_paper.png` (all four models).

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

Figure: `plots/table3/table3_ablation.png`, next to the paper's GPT-4o-mini results. The dots are single rounds.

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

Figure: `plots/advers_protocol.png`.

## 7. Limits to state in the report

- Four of six models, no baselines rerun. One run each, except Qwen2.5-1.5B, which was repeated for the ablation.
- We cannot say what caused the gaps without the authors' predictions.
- The Qwen2.5-3B OpenDom score comes from a rerun with newly built memories, not from the run behind its other
  four scores.
- The paper's Token Length and Average Ranking columns are not reproduced. Token counts were not
  recorded, and ranking needs the baselines.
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
5. **Discussion:** the Qwen2.5-3B gap, the Adversarial scoring with the necklace example, and the k=50 failure.
6. **Limitations:** section 7.
7. **Conclusion.**
8. **Appendix:** Tables 5 and 6 with their figures, and the full settings.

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
