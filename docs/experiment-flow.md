# Experiment flow: memory creation to Table 1

How one A-Mem run works end to end, from the shell entry point to the numbers in
`results/reproduction/tables/table1_amem.csv`.

Diagrams are split by stage because a single graph of the whole pipeline is
unreadable. Read them in order; each one names the functions it covers so you can
jump to the source.

| Stage | Diagram |
|---|---|
| What launches what | [1. Orchestration](#1-orchestration) |
| Which file owns what | [2. Module map](#2-module-map) |
| Shape of the input | [3. Data model](#3-data-model) |
| Memory creation | [4. Phase A: building memory](#4-phase-a-building-memory) · [5. Evolution step](#5-evolution-step-process_memory) |
| Evaluation | [6. Phase B: answering questions](#6-phase-b-answering-questions) |
| Numbers | [7. Scoring and aggregation](#7-scoring-and-aggregation) |

Two models run at the same time, and keeping them apart is the key to reading
everything below:

- **The agent LLM** (e.g. Llama-3.2-1B) runs in a **separate vLLM server process**,
  reached over HTTP. The eval never loads it.
- **The embedding model** (`all-MiniLM-L6-v2`) runs **inside** the eval process and
  does all retrieval. It makes no LLM calls.

---

## 1. Orchestration

`run_all_experiments.sh` serves one model at a time, runs every `k` that model needs
while the server is up, then shuts it down.

```mermaid
flowchart TD
    START["experiments/reproduction/run_all_experiments.sh"] --> ENV["source .env<br/>HF_TOKEN, OPENAI_API_KEY"]
    ENV --> OAI{"RUN_OPENAI=1<br/>and key set?"}
    OAI -->|yes| BG["background: gpt-4o-mini, gpt-4o<br/>k = 40, 50"]
    OAI -->|no| LOCAL
    BG --> LOCAL{"RUN_LOCAL=1?"}

    LOCAL -->|yes| PAIRS["run_pair per model family"]
    PAIRS --> M1["llama3.2-3b &nbsp; k = 10, 20"]
    PAIRS --> M2["llama3.2-1b &nbsp; k = 10"]
    PAIRS --> M3["qwen2.5-3b &nbsp; k = 10, 50"]
    PAIRS --> M4["qwen2.5-1.5b &nbsp; k = 10"]

    M1 --> SE
    M2 --> SE
    M3 --> SE
    M4 --> SE

    SE["serve_and_eval"] --> SKIP{"all result<br/>files exist?"}
    SKIP -->|yes| DONE
    SKIP -->|no| CLEAN["kill_port<br/>wait_for_gpu_free"]
    CLEAN --> LAUNCH["launch_vllm<br/>float16, enforce-eager<br/>max-model-len 8192"]
    LAUNCH --> WAIT{"wait_for_server<br/>poll /v1/models"}
    WAIT -->|server died| LOGFAIL["log error, skip model"]
    WAIT -->|ready| LOOP["for each k:<br/>run_eval"]
    LOOP --> EVAL["test_advanced_robust.py<br/>--backend vllm --retrieve_k k"]
    EVAL --> OUT["results/reproduction/raw/amem_TAG_kK.json"]
    OUT --> LOOP
    LOOP --> STOP["kill server, kill_port"]
    STOP --> DONE["analysis/reproduction/table1.py"]
    DONE --> CSV["results/reproduction/tables/table1_amem.csv"]
```

The **first `k` for a model pays the memory-construction cost; later `k` values reuse
the cache.** That is why all of a model's `k` values run under one server.

---

## 2. Module map

```mermaid
flowchart LR
    SH["run_all_experiments.sh"] -->|subprocess| T["test_advanced_robust.py<br/>evaluate_dataset"]
    SH -->|subprocess| V["vLLM<br/>openai.api_server"]

    T --> LD["load_dataset.py<br/>load_locomo_dataset"]
    T --> AG["RobustAdvancedMemAgent"]
    T --> U["utils.py<br/>score_prediction<br/>aggregate_metrics"]

    AG --> MS["memory_layer_robust.py<br/>RobustAgenticMemorySystem"]
    AG --> LC["RobustLLMController"]

    MS --> NOTE["RobustMemoryNote"]
    MS --> RET["memory_layer.py<br/>SimpleEmbeddingRetriever"]
    MS --> LC

    LC --> VC["RobustVLLMController"]
    VC -->|"HTTP POST /v1/chat/completions"| V

    NOTE --> P["llm_text_parsers.py<br/>prompts + tolerant parsers"]
    MS --> P

    T --> JSON["results/reproduction/raw/*.json"]
    JSON --> TB["analysis/reproduction/table1.py"]
```

`RobustLLMController` picks a backend from `--backend`: `openai`, `ollama`, `sglang`,
`vllm`, or LiteLLM. Only the controller changes; everything above it is identical. This
is the whole of the local-model integration — `RobustVLLMController.get_completion`
posts `{model, messages, temperature, max_tokens: 1000}` with a 120 s timeout and
returns `choices[0].message.content`.

---

## 3. Data model

```mermaid
classDiagram
    class LoCoMoSample {
        sample_id
        qa: List~QA~
        conversation: Conversation
    }
    class Conversation {
        speaker_a
        speaker_b
        sessions: Dict~Session~
    }
    class Session {
        session_id
        date_time
        turns: List~Turn~
    }
    class Turn {
        speaker
        dia_id
        text
    }
    class QA {
        question
        answer
        evidence
        category
        adversarial_answer
    }
    LoCoMoSample --> Conversation
    LoCoMoSample --> QA
    Conversation --> Session
    Session --> Turn
```

`data/locomo10.json` holds **10 samples**, each one conversation plus its questions —
about **1986 questions** in total. Turns become memories; QA drives evaluation.

The five categories are scored separately and map to Table 1 columns: MultiHop,
Temporal, OpenDomain, SingleHop, Adversarial. Category 5 is the adversarial case where
the correct response is to decline.

---

## 4. Phase A: building memory

Runs once per sample, and only if no cache exists. **This is the slow, silent phase** —
nothing is logged between "Creating new memories" and the end of the sample.

```mermaid
flowchart TD
    START["load_or_build(sample_idx, sample)"] --> CACHE{"memory_cache_sample_N.pkl<br/>exists?"}
    CACHE -->|yes| LOAD["unpickle notes<br/>+ load retriever embeddings"]
    LOAD --> STALE{"cache_is_current?"}
    STALE -->|no| WARN["warn: stale cache"]
    STALE -->|yes| READY
    WARN --> READY["agent ready"]

    CACHE -->|no| FLAT["for each session, for each turn:<br/>'Speaker X says : text'<br/>with session date_time"]
    FLAT --> ADD["add_note(content, time)"]

    ADD --> A1["LLM CALL 1<br/>ANALYZE_CONTENT_PROMPT<br/>keywords, context, tags"]
    A1 --> PARSE{"parsed?"}
    PARSE -->|no| RETRY["retry once at temperature 0.3"]
    RETRY --> NOTE
    PARSE -->|yes| NOTE["RobustMemoryNote created"]

    NOTE --> PROC["process_memory<br/>see diagram 5"]
    PROC --> STORE["memories[id] = note<br/>retriever.add_documents"]
    STORE --> EVO{"evolved?<br/>evo_cnt % 100 == 0"}
    EVO -->|yes| CONS["consolidate_memories<br/>rebuild embedding index"]
    EVO -->|no| NEXT
    CONS --> NEXT{"more turns?"}
    NEXT -->|yes| ADD
    NEXT -->|no| SAVE["pickle notes + save embeddings<br/>mark_cache"]
    SAVE --> READY
```

The cache lives in `a_mem/cached_memories_robust_vllm_<model>/` as
`memory_cache_sample_N.pkl`, `retriever_cache_sample_N.pkl`, and
`retriever_cache_embeddings_sample_N.npy`. Delete that directory to force a rebuild.

---

## 5. Evolution step (`process_memory`)

The part that makes A-Mem "agentic": every new note may rewrite its neighbours. One to
three LLM calls per note on top of the analyze call.

```mermaid
flowchart TD
    IN["process_memory(note)"] --> NN["find_related_memories(note.content, k=5)<br/>embedding search, NO LLM"]
    NN --> EMPTY{"neighbours found?"}
    EMPTY -->|no| RET0["return: no evolution"]

    EMPTY -->|yes| D["LLM CALL 2<br/>EVOLUTION_DECISION_PROMPT<br/>note + context + keywords + neighbours"]
    D --> DEC{"parse_evolution_decision"}

    DEC -->|NO_EVOLUTION| RET0
    DEC -->|STRENGTHEN| S
    DEC -->|UPDATE_NEIGHBOR| U
    DEC -->|STRENGTHEN_AND_UPDATE| S

    S["LLM CALL 3<br/>STRENGTHEN_DETAILS_PROMPT"] --> SP["parse_strengthen_details<br/>links to shown neighbours only"]
    SP --> LINK["note.links += connections<br/>note.tags = new tags"]
    LINK --> NEEDU{"also update?"}
    NEEDU -->|yes| U
    NEEDU -->|no| RET1["return: evolved"]

    U["LLM CALL 4<br/>UPDATE_NEIGHBORS_PROMPT"] --> UP["parse_update_neighbors"]
    UP --> APPLY["rewrite neighbours' context + tags<br/>in place"]
    APPLY --> RET1
```

So **1–4 LLM calls per conversation turn**. For a LoCoMo conversation of several
hundred turns that is well over a thousand calls before a single question is answered.
Every parser is plain-text tolerant by design — hence `_robust` — and unparseable
output is absorbed into a `FAILURES` counter rather than crashing.

---

## 6. Phase B: answering questions

About 198 questions per sample, ~2 LLM calls each.

```mermaid
flowchart TD
    Q["for each qa in sample.qa<br/>categories 1..5"] --> KW["LLM CALL 1<br/>generate_query_llm<br/>question to comma-separated keywords"]
    KW --> R["retrieve_memory(keywords, k=retrieve_k)<br/>find_related_memories_raw"]
    R --> SEARCH["embedding search, top k<br/>NO LLM"]
    SEARCH --> EXPAND["expand each hit with its<br/>linked neighbours<br/>content + context + keywords + tags"]
    EXPAND --> CTX["context string"]

    CTX --> CAT{"qa.category"}
    CAT -->|"5 adversarial"| C5["shuffle real answer vs<br/>'Not mentioned in the conversation'<br/>seeded by seed:sample:qa<br/>temperature = temperature_c5"]
    CAT -->|2 temporal| C2["date-aware prompt<br/>temperature 0.7"]
    CAT -->|"1, 3, 4"| C134["short-phrase prompt<br/>temperature 0.7"]

    C5 --> GEN
    C2 --> GEN
    C134 --> GEN
    GEN["LLM CALL 2<br/>get_completion(user_prompt)"] --> FAIL{"call failed?"}
    FAIL -->|yes| EMPTYP["FAILURES['answer'] += 1<br/>scored as empty prediction"]
    FAIL -->|no| PP["parse_plain_text_answer"]
    EMPTYP --> SCORE
    PP --> SCORE["score_prediction<br/>see diagram 7"]
    SCORE --> REC["append to results +<br/>all_metrics + all_categories"]
    REC --> Q
```

Category 5's option order is derived from `random.Random(f"{seed}:{sample_idx}:{qa_idx}")`,
so shuffling is reproducible across runs at the same `--seed`.

`retrieve_k` is the **only** thing the k-sweep varies, and it enters here — the memory
built in Phase A is identical across k.

---

## 7. Scoring and aggregation

No LLM judge. Every metric is computed locally, so results are deterministic given the
predictions.

```mermaid
flowchart TD
    P["prediction + qa"] --> REF["reference = qa.reference(legacy_c5)"]
    REF --> M["calculate_metrics"]
    M --> R1["ROUGE-1/2/L F<br/>rouge_score"]
    M --> R2["BLEU-1..4<br/>nltk, smoothed"]
    M --> R3["BERTScore P/R/F1<br/>bert_score, own model"]
    M --> R4["METEOR"]
    M --> R5["SBERT cosine similarity"]

    R1 --> C5Q{"category 5?"}
    R2 --> C5Q
    R3 --> C5Q
    R4 --> C5Q
    R5 --> C5Q
    C5Q -->|yes| NM["is_not_mentioned<br/>declines AND avoids trap"]
    C5Q -->|no| AGG
    NM --> AGG["aggregate_metrics<br/>overall + per category"]

    AGG --> JSON["results/reproduction/raw/amem_TAG_kK.json<br/>aggregate_metrics, individual_results,<br/>llm_failures, cached_samples, seed"]
    JSON --> T1["analysis/reproduction/table1.py"]
    T1 --> PICK["per category, read the run whose k<br/>matches PAPER_K for that model"]
    PICK --> CMP["compare F1 and BLEU-1<br/>against paper values, print diff"]
    CMP --> CSV["results/reproduction/tables/table1_amem.csv"]
```

`table1.py` reads **one category from each k**, which is why a model is incomplete until
every `k` in its `PAPER_K` row has a result file. For `llama3.2-3b` that is k=10 and
k=20; for `qwen2.5-3b`, k=10 and k=50.

---

## LLM call budget

Why a single cell takes hours on a small GPU:

| Work | Calls | Count per sample | Subtotal |
|---|---|---|---|
| Analyze each turn | 1 per turn | hundreds of turns | hundreds |
| Evolution decision | 1 per turn | hundreds | hundreds |
| Strengthen / update neighbours | 0–2 per turn | conditional | up to hundreds |
| Query keywords | 1 per question | ~198 | ~198 |
| Answer | 1 per question | ~198 | ~198 |

Phase A dominates on the first run and disappears on later `k` values. Phase B is the
fixed cost of every run.

---

## Notes and gotchas

- **`retrieve_memory_llm` is dead code.** It is defined on the agent but never called;
  `answer_question` sets `context = raw_context` directly. There is no LLM re-ranking of
  retrieved memories in this path.
- **`max_tokens` is 1000.** Generations that hit it are truncated mid-output and show up
  as `finished_reason="length"` in vLLM's `/metrics`. Truncated notes degrade memory
  quality silently.
- **Failures are absorbed, not raised.** Check `llm_failures` in the result JSON and the
  `LLM failures absorbed in this run` log line. A small model can produce many.
- **BERTScore loads a third model inside the eval process** while vLLM holds most of the
  GPU. Its wrapper returns `0.0` on exception, so an OOM shows up as zeroed BERTScore
  columns rather than a crash.
- **Two logs per run.** `logs/amem_<tag>_k<k>.log` is the subprocess's stdout;
  `a_mem/logs/eval_robust_<model>_.../*.log` is the eval's own logger. Because the model
  name contains `/`, the second path nests under a `eval_robust_meta-llama/` directory.
- **The index can be stale by design.** `consolidate_memories` only rebuilds every
  `evo_threshold = 100` evolutions, matching the paper's behaviour, so neighbour edits
  are not immediately searchable.

## Source index

| Concern | Location |
|---|---|
| Orchestration | [experiments/reproduction/run_all_experiments.sh](../experiments/reproduction/run_all_experiments.sh) |
| Eval driver | [a_mem/test_advanced_robust.py](../a_mem/test_advanced_robust.py) `evaluate_dataset` |
| Agent wrapper | `RobustAdvancedMemAgent` same file |
| Memory system | [a_mem/memory_layer_robust.py](../a_mem/memory_layer_robust.py) `RobustAgenticMemorySystem` |
| Backends | same file, `Robust*Controller` |
| Prompts / parsers | [a_mem/llm_text_parsers.py](../a_mem/llm_text_parsers.py) |
| Retriever | [a_mem/memory_layer.py](../a_mem/memory_layer.py) `SimpleEmbeddingRetriever` |
| Metrics | [a_mem/utils.py](../a_mem/utils.py) |
| Dataset types | [a_mem/load_dataset.py](../a_mem/load_dataset.py) |
| Table 1 | [analysis/reproduction/table1.py](../analysis/reproduction/table1.py) |
