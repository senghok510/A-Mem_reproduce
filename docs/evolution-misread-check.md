# Does A-Mem misread "no evolution"? Test result

**Result: 0 of 1,000 decisions were misread** (Qwen2.5-1.5B, 26 December 2026). The bug exists in the code, but this model did not trigger it.

## The question

A-Mem asks the model whether old notes should change. If the reply is not in the requested format, the authors' code searches it for words such as "strengthen" and "update" ([llm_text_parsers.py](../a_mem/llm_text_parsers.py#L254-L264), lines 254–264). This reply is therefore read as **strengthen and update**, the opposite of what it says:

> NO_EVOLUTION. There is no need to strengthen links or update neighbors.

We wanted to know how often a real model writes such a reply.

## What we did

1. Took the memories of the full A-Mem run (ablation, round 2).
2. Rebuilt 1,000 decision prompts, 100 per conversation, spread evenly over each one.
3. Sent them to the model with the authors' own client and settings (temperature 0.7).
4. Read the replies with the authors' own parser, and checked whether the word search was needed.

## Results

| | Replies |
|---|---|
| Decision field was exactly one of the four options | **1,000 (100%)** |
| Word search needed | 0 |
| Misread | **0** |
| Empty or failed | 0 |

With 0 cases in 1,000, the real rate is probably below about 0.4% (95% upper limit).

| Decision | Share |
|---|---|
| UPDATE_NEIGHBOR | 32.3% |
| STRENGTHEN | 24.4% |
| NO_EVOLUTION | 23.3% |
| STRENGTHEN_AND_UPDATE | 20.0% |

So the model asks to rewrite old notes in about **52%** of decisions.

## What this means

- **A fix for this bug is not worth building for Qwen2.5-1.5B.** Forcing the format with structured output would not change how these decisions are read.
- The bug does not explain the ablation results.
- The larger problem is what the model writes *after* deciding to update: see [placeholder-context-issue.md](placeholder-context-issue.md).

## Limits

- **One model only.** Llama-3.2-1B and Qwen2.5-3B may follow the format less well.
- **The prompts are close to the originals, not identical.** They use the final memories, in which about half of the contexts had been replaced by example text. The original prompts probably had fewer of these.
- We checked whether the code reads the decision correctly, not whether the decision is a good one.

## Run it again

```bash
experiments/run_evolution_misread.sh
```

It takes about 7 minutes and needs a free GPU and the round 2 memories, which are not in git. All replies are in `results/evolution_misread/qwen2.5-1.5b.json`.
