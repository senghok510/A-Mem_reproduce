# Example text from the prompt is saved as a note's context

**Status:** found on 26 December 2026, not fixed. To deal with later.

## The problem in short

After the full A-Mem run with Qwen2.5-1.5B (k=10, round 2), **2,969 of 5,882 notes (50%)** have exactly this text as their context:

> updated context sentence

This is not a description of the message. It is example text from the authors' prompt. The model copied it, and the code saved it over the real context. The original message is not lost, only its context.

## The prompt

`UPDATE_NEIGHBORS_PROMPT`, in [a_mem/llm_text_parsers.py](../a_mem/llm_text_parsers.py#L180-L201), lines 180–201. It is used when A-Mem decides to rewrite old notes (memory evolution).

```text
Given the new memory and its neighbor memories, update each neighbor's context and tags based on a holistic understanding of all these memories together.

New memory:
- Content: {content}
- Context: {context}

Neighbor memories:
{nearest_neighbors_memories}

For each neighbor (indexed 0 to {max_neighbor_idx}), provide updated context and tags. If no change is needed, repeat the original values.

Respond using EXACTLY this format (one block per neighbor):

NEIGHBOR 0:
CONTEXT: updated context sentence
TAGS: tag1, tag2, tag3

NEIGHBOR 1:
CONTEXT: updated context sentence
TAGS: tag1, tag2, tag3

(continue for all {neighbor_count} neighbors)
```

Two parts of it can mislead a small model:

- `CONTEXT: updated context sentence` looks like text to repeat, especially after "EXACTLY this format".
- "Repeat the original values" may be why some notes have the tag `[original value]`. This is a guess.

## How it happens

1. A new message arrives and A-Mem decides to update up to five old notes.
2. The model copies `updated context sentence` instead of writing a context.
3. The code checks only that the new context is not empty, then replaces the old one ([memory_layer_robust.py](../a_mem/memory_layer_robust.py#L558-L561), lines 558–561):

```python
if upd["tags"]:
    notetmp.tags = upd["tags"]
if upd["context"]:
    notetmp.context = upd["context"]
```

The old context is not kept anywhere.

## Evidence

| Version | Notes checked | Context contains the example text |
|---|---|---|
| Full A-Mem (round 2) | 5,882 | **3,011** (2,969 are exactly this text) |
| Full A-Mem (round 3) | 5,882 | 3,047 are exactly this text (52%) |
| Without evolution (`no_me`, rounds 2 and 3) | 5,882 each | 0 |
| Without links and evolution (`no_lg_me`, rounds 1 to 3) | 5,882 each | 0 |

**Qwen2.5-3B has it too.** After its k=50 rerun, 1,679 of 5,882 notes (29%) have exactly this text as their context. About 1,000 notes also have the prompt's example tags, `tag1`, `tag2` and `tag3`.

**Llama-3.2-3B does not have this problem.** In its full A-Mem memories from the Table 1 run, 0 of 5,882 notes contain the example text. We did not record how often it chose to rewrite old notes, so we cannot say whether it writes better contexts or rewrites less often.

For Qwen2.5-1.5B, it appears only when old notes can be rewritten, and it affects every conversation (round 2):

| Conversation | Notes | Exactly the example text | Share |
|---|---|---|---|
| 0 | 419 | 231 | 55% |
| 1 | 369 | 229 | 62% |
| 2 | 663 | 360 | 54% |
| 3 | 629 | 294 | 47% |
| 4 | 680 | 327 | 48% |
| 5 | 675 | 313 | 46% |
| 6 | 689 | 276 | 40% |
| 7 | 681 | 284 | 42% |
| 8 | 509 | 283 | 56% |
| 9 | 568 | 372 | 65% |

**A real example** (conversation 0, note 2)

Message: *"I went to a LGBTQ support group yesterday and it was so powerful."*

| | Context | Tags |
|---|---|---|
| Without evolution | Caroline attended an LGBTQ support group and found it profoundly impactful. | Support Group, Power, Experience |
| Full A-Mem | updated context sentence | none |

These are two separate runs, so the first row shows what a normal context looks like, not the exact text that was overwritten.

## Where it comes from

The authors' code, when used with a small model. The four main files in `a_mem/` were compared with the authors' version on GitHub (commit `f9a173d`) and are identical. The ablation script does not change this step in the full version.

The authors' other version (`memory_layer.py`, strict JSON) uses a different prompt. We have not tested it for this problem.

## What we do not know yet

- **Does it lower the scores?** The final context is shown to the model when it answers. Over rounds 2 and 3, `no_me` and `full` did not differ measurably (-0.1 ±1.0 F1 over all non-Adversarial questions). That compares evolution as a whole, so it does not isolate this problem.
- **Was the Table 1 run affected?** Probably for Qwen2.5-1.5B, since it used the same code, model and settings. Its memory files are gone, so we cannot check.
- **Are other models affected?** Qwen2.5-3B is, Llama-3.2-3B is not. Llama-3.2-1B and the GPT models used in the paper were not checked.

## Ideas for a fix

Put any fix in `extension/`, never in `a_mem/`.

1. **Reject the example text:** if the new context is `updated context sentence`, keep the old one. Smallest change, and the prompt stays the same.
2. **Change the prompt:** use a clear placeholder such as `<one sentence about this neighbor>`. The model could still copy it, so keep the check from idea 1.
3. **Keep the old context** next to the new one, so that a bad rewrite can be undone.

**Suggested test:** compare full A-Mem, full A-Mem with idea 1, and `no_me`, with the same model and conversations. If idea 1 beats full A-Mem by more than the difference between repeated runs, this problem was hurting the scores.

## How to count it again

Run from the repo root. It needs the memory files in `a_mem/cached_memories_ablation_qwen2.5-1.5b_full_run2/`, which are not in git.

```bash
.venv/bin/python - <<'PY'
import glob, pickle, sys
sys.path.insert(0, "a_mem")
import memory_layer_robust  # needed to load the notes
files = glob.glob("a_mem/cached_memories_ablation_qwen2.5-1.5b_full_run2/*/*/memory_cache_sample_*.pkl")
notes = [m for f in files for m in pickle.load(open(f, "rb")).values()]
bad = sum(m.context.strip().lower() == "updated context sentence" for m in notes)
print(f"{bad} of {len(notes)} notes")
PY
```

**Related:** limitation 7 in [amem-limitations.md](amem-limitations.md#7-meaningless-text-can-be-saved-as-a-context).
