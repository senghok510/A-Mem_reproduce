"""ECT-QA extension pipeline reusing the unmodified A-MEM robust memory layer.

Provides chronological transcript chunking, temporal leakage checks,
Drive-friendly checkpointed Stage-1 (2020-2023) -> Stage-2 (+2024) incremental
memory evolution, resumable QA execution, and evaluation helpers backed by
`a_mem/`.
"""

from __future__ import annotations

import copy
import json
import os
import pickle
import random
import re
import signal
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.error import URLError
from urllib.request import urlopen

QUARTER_ORDER: Dict[str, int] = {"q1": 1, "q2": 2, "q3": 3, "q4": 4}

UNANSWERABLE_PHRASES: Tuple[str, ...] = (
    "unanswerable",
    "not mentioned",
    "no information",
    "not provided",
    "cannot be determined",
    "insufficient information",
    "does not contain",
    "not available in the context",
)

ECT_QA_PROMPT_TEMPLATE = (
    "You are answering a financial question using retrieved excerpts from "
    "earnings call transcripts.\n"
    "Context:\n{context}\n\n"
    "Instructions:\n"
    "- Answer concisely using exact numbers, quarters, years, and company "
    "names from the context whenever possible.\n"
    "- Pay strict attention to fiscal years and quarters.\n"
    "- If the context does not contain sufficient evidence to answer the "
    "question, reply with exactly: unanswerable\n\n"
    "Question: {question}\n"
    "Short answer:"
)


@dataclass(frozen=True)
class TranscriptChunk:
    """One chronological chunk from an earnings call transcript."""

    chunk_id: str
    stock_code: str
    company_name: str
    sector: str
    year: int
    quarter: str
    split: str
    chunk_idx: int
    timestamp: str
    content: str


@dataclass(frozen=True)
class ECTQuestion:
    """One local question from ECT-QA with temporal evidence metadata."""

    question_id: str
    split: str
    question: str
    answer: str
    question_type: str
    reasoning_type: str
    num_hops: int
    evidence_companies: Tuple[str, ...]
    evidence_years: Tuple[int, ...]

    @property
    def is_unanswerable(self) -> bool:
        return self.answer.strip().lower() == "unanswerable"


def ensure_amem_on_path(repo_root: Path) -> Path:
    """Add `a_mem/` to `sys.path` so upstream modules can be imported as-is."""
    amem_dir = Path(repo_root).resolve() / "a_mem"
    if not amem_dir.is_dir():
        raise FileNotFoundError(f"a_mem directory not found at {amem_dir}")
    amem_str = str(amem_dir)
    if amem_str not in sys.path:
        sys.path.insert(0, amem_str)
    return amem_dir


def _safe_tag(text: str) -> str:
    """Convert a ticker or model name into a filesystem-safe identifier."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip()).strip("_")


def _atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON via a temporary file so Colab disconnects never corrupt it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    os.replace(tmp_path, path)


def _atomic_write_pickle(path: Path, obj: Any) -> None:
    """Write pickle via a temporary file for crash-safe Drive checkpoints."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "wb") as handle:
        pickle.dump(obj, handle)
    os.replace(tmp_path, path)


# ---------------------------------------------------------------------------
# Data loading, chronological chunking, and leakage checks
# ---------------------------------------------------------------------------


def load_transcripts(
    data_dir: Path,
    split: str,
    companies: Optional[Iterable[str]] = None,
) -> List[Dict[str, Any]]:
    """Load ECT-QA transcripts for a split in strict chronological order."""
    split_dir = Path(data_dir) / "data" / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Transcript split directory missing: {split_dir}")

    allowed = set(companies) if companies is not None else None
    docs: List[Dict[str, Any]] = []
    for path in sorted(split_dir.glob("*.json")):
        with open(path, "r", encoding="utf-8") as handle:
            doc = json.load(handle)
        if allowed is not None and doc["stock_code"] not in allowed:
            continue
        docs.append(doc)

    docs.sort(
        key=lambda d: (
            int(d["year"]),
            QUARTER_ORDER[str(d["quarter"]).lower()],
            d["stock_code"],
        )
    )
    return docs


def parse_speaker_turns(cleaned_content: str) -> List[Tuple[str, List[str]]]:
    """Split cleaned transcript text into `(speaker, paragraphs)` turns.

    ECT-QA transcripts format speakers either as `Operator` on its own line or
    as a three-line header `<Name>\\n--\\n<Title>`.
    """
    lines = [ln.strip() for ln in cleaned_content.splitlines() if ln.strip()]
    turns: List[Tuple[str, List[str]]] = []
    current_speaker = "Transcript"
    current_paragraphs: List[str] = []

    idx = 0
    while idx < len(lines):
        line = lines[idx]
        if idx + 2 < len(lines) and lines[idx + 1] == "--":
            if current_paragraphs:
                turns.append((current_speaker, current_paragraphs))
                current_paragraphs = []
            current_speaker = f"{line} ({lines[idx + 2]})"
            idx += 3
            continue

        if line.lower() == "operator":
            if current_paragraphs:
                turns.append((current_speaker, current_paragraphs))
                current_paragraphs = []
            current_speaker = "Operator"
            idx += 1
            continue

        current_paragraphs.append(line)
        idx += 1

    if current_paragraphs:
        turns.append((current_speaker, current_paragraphs))
    return turns


def chunk_transcript(
    doc: Dict[str, Any],
    split: str,
    max_words: int = 280,
) -> List[TranscriptChunk]:
    """Chunk one transcript sequentially while respecting speaker boundaries."""
    stock_code = doc["stock_code"]
    company_name = doc["company_name"]
    sector = doc["sector"]
    year = int(doc["year"])
    quarter = str(doc["quarter"]).lower()
    timestamp = f"{year}-{quarter.upper()}"

    raw_chunks: List[Tuple[str, str]] = []
    for speaker, paragraphs in parse_speaker_turns(doc["cleaned_content"]):
        buffer: List[str] = []
        buffer_words = 0

        for paragraph in paragraphs:
            words = paragraph.split()
            if len(words) > max_words:
                if buffer:
                    raw_chunks.append((speaker, " ".join(buffer)))
                    buffer, buffer_words = [], 0
                for start in range(0, len(words), max_words):
                    raw_chunks.append(
                        (speaker, " ".join(words[start : start + max_words]))
                    )
                continue

            if buffer and buffer_words + len(words) > max_words:
                raw_chunks.append((speaker, " ".join(buffer)))
                buffer, buffer_words = [], 0

            buffer.append(paragraph)
            buffer_words += len(words)

        if buffer:
            raw_chunks.append((speaker, " ".join(buffer)))

    chunks: List[TranscriptChunk] = []
    for chunk_idx, (speaker, text) in enumerate(raw_chunks):
        header = f"[{company_name} ({stock_code}) | {timestamp} | {speaker}]"
        chunks.append(
            TranscriptChunk(
                chunk_id=f"{_safe_tag(stock_code)}_{year}_{quarter}_{chunk_idx:03d}",
                stock_code=stock_code,
                company_name=company_name,
                sector=sector,
                year=year,
                quarter=quarter,
                split=split,
                chunk_idx=chunk_idx,
                timestamp=timestamp,
                content=f"{header} {text}",
            )
        )
    return chunks


def build_chronological_chunks(
    data_dir: Path,
    split: str,
    companies: Optional[Iterable[str]] = None,
    max_words: int = 280,
) -> List[TranscriptChunk]:
    """Build all transcript chunks for a split in strict chronological order."""
    docs = load_transcripts(data_dir, split=split, companies=companies)
    chunks: List[TranscriptChunk] = []
    for doc in docs:
        chunks.extend(chunk_transcript(doc, split=split, max_words=max_words))
    return chunks


def load_local_questions(data_dir: Path, split: str) -> List[ECTQuestion]:
    """Load `local_questions_{split}.json` into typed `ECTQuestion` objects."""
    q_path = Path(data_dir) / "questions" / f"local_questions_{split}.json"
    with open(q_path, "r", encoding="utf-8") as handle:
        raw_items = json.load(handle)

    questions: List[ECTQuestion] = []
    for idx, item in enumerate(raw_items):
        evidence = item.get("evidence_list", [])
        ev_companies = tuple(sorted({e["stock_code"] for e in evidence}))
        ev_years = tuple(sorted({int(e["year"]) for e in evidence}))
        questions.append(
            ECTQuestion(
                question_id=f"{split}_{idx:04d}",
                split=split,
                question=item["question"],
                answer=str(item["answer"]),
                question_type=item.get("question_type", "unknown"),
                reasoning_type=item.get("reasoning_type", "unknown"),
                num_hops=int(item.get("num_hops", 0)),
                evidence_companies=ev_companies,
                evidence_years=ev_years,
            )
        )
    return questions


def get_company_catalog(data_dir: Path) -> Dict[str, Dict[str, str]]:
    """Return `{stock_code: {'company_name': ..., 'sector': ...}}` for corpus."""
    catalog: Dict[str, Dict[str, str]] = {}
    for doc in load_transcripts(data_dir, split="old"):
        catalog[doc["stock_code"]] = {
            "company_name": doc["company_name"],
            "sector": doc["sector"],
        }
    return catalog


def _company_aliases(company_name: str) -> List[str]:
    """Generate lowercase surface aliases for matching unanswerable questions."""
    stripped = re.sub(
        r",?\s*(Inc\.?|Corp\.?|Corporation|L\.P\.?|plc|Company|Group|"
        r"Incorporated|U\.S\.A\.?)\b\.?",
        "",
        company_name,
        flags=re.IGNORECASE,
    ).strip()
    candidates = {company_name.lower(), stripped.lower()}
    if stripped.lower().startswith("the "):
        candidates.add(stripped[4:].lower())
    first_word = stripped.split()[0].lower() if stripped.split() else ""
    if len(first_word) >= 5 and first_word not in {
        "home",
        "iron",
        "realty",
        "simon",
        "western",
        "enterprise",
        "marathon",
        "american",
    }:
        candidates.add(first_word)
    return sorted({c for c in candidates if len(c) >= 3}, key=len, reverse=True)


def match_question_companies(
    question: ECTQuestion,
    catalog: Dict[str, Dict[str, str]],
) -> Tuple[str, ...]:
    """Identify target companies from `evidence_list` or question text."""
    if question.evidence_companies:
        return question.evidence_companies
    q_lower = question.question.lower()
    matched = [
        sc
        for sc, info in catalog.items()
        if any(alias in q_lower for alias in _company_aliases(info["company_name"]))
    ]
    return tuple(sorted(matched))


def filter_questions_for_companies(
    questions: Sequence[ECTQuestion],
    companies: Iterable[str],
    catalog: Dict[str, Dict[str, str]],
    out_of_corpus_unanswerable: int = 0,
    seed: int = 42,
) -> List[ECTQuestion]:
    """Filter questions solvable from `companies` plus matching unanswerables."""
    selected = set(companies)
    kept: List[ECTQuestion] = []
    out_of_corpus: List[ECTQuestion] = []

    for q in questions:
        if not q.is_unanswerable:
            if q.evidence_companies and set(q.evidence_companies).issubset(selected):
                kept.append(q)
            continue

        mentioned = set(match_question_companies(q, catalog))
        if mentioned and mentioned.issubset(selected):
            kept.append(q)
        elif not mentioned:
            out_of_corpus.append(q)

    if out_of_corpus_unanswerable > 0 and out_of_corpus:
        rng = random.Random(seed)
        sample_size = min(out_of_corpus_unanswerable, len(out_of_corpus))
        kept.extend(rng.sample(out_of_corpus, sample_size))

    return kept


def verify_no_temporal_leakage(
    old_chunks: Sequence[TranscriptChunk],
    new_chunks: Sequence[TranscriptChunk],
    old_questions: Sequence[ECTQuestion],
) -> Dict[str, Any]:
    """Assert strict chronological order and zero 2024 leakage into Stage 1."""
    assert old_chunks, "old_chunks must not be empty"
    assert new_chunks, "new_chunks must not be empty"

    for label, chunks, max_yr, min_yr in (
        ("old", old_chunks, 2023, 2020),
        ("new", new_chunks, 2024, 2024),
    ):
        last_key_by_company: Dict[str, Tuple[int, int, int]] = {}
        for ch in chunks:
            assert min_yr <= ch.year <= max_yr, (
                f"Temporal violation in {label}: {ch.chunk_id} has year {ch.year}"
            )
            key = (ch.year, QUARTER_ORDER[ch.quarter], ch.chunk_idx)
            prev = last_key_by_company.get(ch.stock_code)
            if prev is not None:
                assert key > prev, (
                    f"Non-chronological order for {ch.stock_code}: {prev} -> {key}"
                )
            last_key_by_company[ch.stock_code] = key

    for q in old_questions:
        if q.evidence_years:
            assert max(q.evidence_years) <= 2023, (
                f"Stage-1 question {q.question_id} references future year "
                f"{max(q.evidence_years)}"
            )

    return {
        "old_chunks": len(old_chunks),
        "new_chunks": len(new_chunks),
        "old_year_range": (
            min(c.year for c in old_chunks),
            max(c.year for c in old_chunks),
        ),
        "new_year_range": (
            min(c.year for c in new_chunks),
            max(c.year for c in new_chunks),
        ),
        "old_questions_verified": len(old_questions),
    }


# ---------------------------------------------------------------------------
# vLLM server lifecycle helpers (matches experiments/reproduction/run_all_experiments.sh)
# ---------------------------------------------------------------------------


def _is_vllm_serving_model(port: int, model: str) -> bool:
    """Return True if a vLLM server on `port` is already serving `model`."""
    try:
        with urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as resp:
            if resp.status != 200:
                return False
            payload = json.loads(resp.read().decode("utf-8"))
        served = {item.get("id") for item in payload.get("data", [])}
        return model in served
    except Exception:
        return False


def start_vllm_server(
    model: str,
    port: int = 30000,
    max_model_len: int = 8192,
    gpu_memory_utilization: float = 0.70,
    dtype: str = "float16",
    log_path: Optional[Path] = None,
    timeout_seconds: int = 300,
) -> Optional[subprocess.Popen]:
    """Launch a local vLLM OpenAI-compatible server and wait until ready.

    If `port` is already serving `model` (e.g., when re-running a notebook cell),
    reuses the existing server and returns `None`.
    """
    if _is_vllm_serving_model(port, model):
        print(f"Reusing already-running vLLM server for {model} on port {port}.")
        return None

    log_file = (
        open(log_path, "w", encoding="utf-8") if log_path is not None else subprocess.DEVNULL
    )
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--tensor-parallel-size",
        "1",
        "--trust-remote-code",
        "--dtype",
        dtype,
        "--enforce-eager",
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--max-model-len",
        str(max_model_len),
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    health_url = f"http://127.0.0.1:{port}/v1/models"
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"vLLM server exited prematurely (code {proc.returncode}). "
                f"Check log: {log_path}"
            )
        try:
            with urlopen(health_url, timeout=3) as resp:
                if resp.status == 200:
                    return proc
        except URLError:
            pass
        time.sleep(3)

    stop_vllm_server(proc)
    raise TimeoutError(f"vLLM server did not become ready within {timeout_seconds}s")


def stop_vllm_server(
    proc: Optional[subprocess.Popen],
    port: Optional[int] = None,
) -> None:
    """Terminate the vLLM server process group so GPU VRAM is released."""
    if proc is not None and proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=15)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                proc.kill()
        return

    if port is not None:
        subprocess.run(
            ["pkill", "-f", f"vllm.entrypoints.openai.api_server.*--port {port}"],
            check=False,
        )


# ---------------------------------------------------------------------------
# A-MEM wrapper, Drive checkpointing, and two-stage incremental execution
# ---------------------------------------------------------------------------


def create_amem_agent(
    repo_root: Path,
    model: str,
    backend: str = "vllm",
    retrieve_k: int = 10,
    port: int = 30000,
    refresh_index: bool = False,
) -> Any:
    """Instantiate the unmodified upstream `RobustAdvancedMemAgent`."""
    ensure_amem_on_path(repo_root)
    from test_advanced_robust import RobustAdvancedMemAgent

    return RobustAdvancedMemAgent(
        model=model,
        backend=backend,
        retrieve_k=retrieve_k,
        temperature_c5=0.5,
        sglang_host="http://127.0.0.1",
        sglang_port=port,
        refresh_index=refresh_index,
    )


def _checkpoint_paths(cache_dir: Path, tag: str) -> Tuple[Path, Path, Path]:
    return (
        cache_dir / f"memory_cache_{tag}.pkl",
        cache_dir / f"retriever_cache_{tag}.pkl",
        cache_dir / f"retriever_cache_embeddings_{tag}.npy",
    )


def save_memory_checkpoint(
    repo_root: Path,
    agent: Any,
    cache_dir: Path,
    tag: str,
) -> None:
    """Save A-MEM notes and retriever index to Drive in upstream cache format."""
    ensure_amem_on_path(repo_root)
    from memory_layer import mark_cache

    cache_dir.mkdir(parents=True, exist_ok=True)
    mem_path, ret_path, emb_path = _checkpoint_paths(cache_dir, tag)
    _atomic_write_pickle(mem_path, agent.memory_system.memories)
    agent.memory_system.retriever.save(str(ret_path), str(emb_path))
    mark_cache(str(mem_path))


def load_memory_checkpoint(
    repo_root: Path,
    agent: Any,
    cache_dir: Path,
    tag: str,
) -> bool:
    """Load A-MEM notes and retriever index from Drive if present."""
    ensure_amem_on_path(repo_root)
    from memory_layer import cache_is_current

    mem_path, ret_path, emb_path = _checkpoint_paths(cache_dir, tag)
    if not mem_path.exists():
        return False

    with open(mem_path, "rb") as handle:
        agent.memory_system.memories = pickle.load(handle)

    if ret_path.exists() and emb_path.exists():
        agent.memory_system.retriever = agent.memory_system.retriever.load(
            str(ret_path), str(emb_path)
        )
    else:
        agent.memory_system.consolidate_memories()

    if not cache_is_current(str(mem_path)):
        print(f"[warn] Checkpoint {mem_path.name} was written by an older MEMORY_VERSION.")
    return True


def build_or_load_company_memory(
    repo_root: Path,
    stock_code: str,
    stage: str,
    chunks: Sequence[TranscriptChunk],
    cache_dir: Path,
    model: str,
    backend: str = "vllm",
    port: int = 30000,
    retrieve_k: int = 10,
    refresh_index: bool = False,
    checkpoint_every: int = 30,
) -> Any:
    """Build or resume a company's A-MEM store for `old` or `full` (+2024).

    Stage `full` loads the Stage-1 `old` checkpoint and incrementally ingests
    2024 chunks via `add_memory()`, preserving A-MEM's organic memory evolution
    without rebuilding 2020-2023 memories.
    """
    if stage not in ("old", "full"):
        raise ValueError(f"stage must be 'old' or 'full', got {stage!r}")

    safe_code = _safe_tag(stock_code)
    final_tag = f"{safe_code}_{stage}"
    partial_tag = f"{safe_code}_{stage}_partial"

    agent = create_amem_agent(
        repo_root=repo_root,
        model=model,
        backend=backend,
        retrieve_k=retrieve_k,
        port=port,
        refresh_index=refresh_index,
    )

    if load_memory_checkpoint(repo_root, agent, cache_dir, final_tag):
        print(
            f"[cache hit] {stock_code} ({stage}): "
            f"{len(agent.memory_system.memories)} notes loaded."
        )
        return agent

    # Resume from a partial checkpoint if a prior Colab session disconnected.
    base_count = 0
    if load_memory_checkpoint(repo_root, agent, cache_dir, partial_tag):
        existing = len(agent.memory_system.memories)
        if stage == "full":
            old_mem_path = _checkpoint_paths(cache_dir, f"{safe_code}_old")[0]
            with open(old_mem_path, "rb") as handle:
                base_count = len(pickle.load(handle))
        start_idx = existing - base_count
        print(
            f"[resume] {stock_code} ({stage}): resuming from chunk "
            f"{start_idx}/{len(chunks)}."
        )
    elif stage == "full":
        loaded_old = load_memory_checkpoint(
            repo_root, agent, cache_dir, f"{safe_code}_old"
        )
        if not loaded_old:
            raise FileNotFoundError(
                f"Stage-1 cache missing for {stock_code}; build stage='old' first."
            )
        base_count = len(agent.memory_system.memories)
        start_idx = 0
        print(
            f"[incremental] {stock_code}: loaded {base_count} old notes; "
            f"ingesting {len(chunks)} new (2024) chunks."
        )
    else:
        start_idx = 0
        print(f"[build] {stock_code} (old): ingesting {len(chunks)} chunks.")

    t0 = time.time()
    for offset, chunk in enumerate(chunks[start_idx:], start=start_idx + 1):
        agent.add_memory(chunk.content, time=chunk.timestamp)
        if offset % checkpoint_every == 0 and offset < len(chunks):
            save_memory_checkpoint(repo_root, agent, cache_dir, partial_tag)
            elapsed = time.time() - t0
            print(
                f"  [{stock_code} | {stage}] {offset}/{len(chunks)} chunks "
                f"checkpointed ({elapsed:.0f}s elapsed)"
            )

    save_memory_checkpoint(repo_root, agent, cache_dir, final_tag)
    for leftover in _checkpoint_paths(cache_dir, partial_tag):
        if leftover.exists():
            leftover.unlink()
        ver = Path(str(leftover) + ".version")
        if ver.exists():
            ver.unlink()

    print(
        f"[saved] {stock_code} ({stage}): {len(agent.memory_system.memories)} "
        f"total notes ({time.time() - t0:.1f}s)."
    )
    return agent


def answer_ect_question(
    repo_root: Path,
    agent: Any,
    question: str,
    temperature: float = 0.0,
) -> Tuple[str, str, str]:
    """Answer an ECT-QA question using A-MEM keyword retrieval + graph links."""
    ensure_amem_on_path(repo_root)
    from llm_text_parsers import parse_plain_text_answer
    from memory_layer import FAILURES

    keywords = agent.generate_query_llm(question)
    raw_context = agent.retrieve_memory(keywords, k=agent.retrieve_k)
    user_prompt = ECT_QA_PROMPT_TEMPLATE.format(
        context=raw_context,
        question=question,
    )
    try:
        raw_response = agent.memory_system.llm_controller.llm.get_completion(
            user_prompt,
            temperature=temperature,
        )
        prediction = parse_plain_text_answer(raw_response)
    except Exception as exc:
        print(f"[warn] answer generation failed: {exc}")
        FAILURES["answer"] += 1
        prediction = ""
    return prediction, keywords, raw_context


def _safe_pool_memories(repo_root: Path, agents: Sequence[Any]) -> Any:
    """Call upstream `pool_memories` without mutating `agents[0]` in place."""
    ensure_amem_on_path(repo_root)
    from test_advanced_robust import pool_memories

    first = copy.copy(agents[0])
    first.memory_system = copy.copy(agents[0].memory_system)
    first.memory_system.retriever = copy.copy(agents[0].memory_system.retriever)
    return pool_memories([first, *agents[1:]])


def run_resumable_qa(
    repo_root: Path,
    questions: Sequence[ECTQuestion],
    agents_by_company: Dict[str, Any],
    catalog: Dict[str, Dict[str, str]],
    output_path: Path,
    pooled: bool = False,
    temperature: float = 0.0,
    save_every: int = 10,
    retry_empty: bool = True,
) -> List[Dict[str, Any]]:
    """Run QA with per-question resume support persisted to Google Drive.

    When `retry_empty=True`, previously saved rows with empty predictions
    (e.g., from a context-length HTTP 400 failure) are automatically retried.
    """
    ensure_amem_on_path(repo_root)

    existing: Dict[str, Dict[str, Any]] = {}
    if output_path.exists():
        with open(output_path, "r", encoding="utf-8") as handle:
            saved = json.load(handle)
        if retry_empty:
            existing = {
                row["question_id"]: row
                for row in saved
                if str(row.get("prediction", "")).strip()
            }
            skipped_empty = len(saved) - len(existing)
            if skipped_empty:
                print(
                    f"[resume QA] Retrying {skipped_empty} previously empty "
                    f"predictions; keeping {len(existing)} valid rows."
                )
            else:
                print(
                    f"[resume QA] Loaded {len(existing)}/{len(questions)} "
                    "saved predictions."
                )
        else:
            existing = {row["question_id"]: row for row in saved}
            print(
                f"[resume QA] Loaded {len(existing)}/{len(questions)} "
                "saved predictions."
            )

    pooled_agent = None
    if pooled or any(len(q.evidence_companies) != 1 for q in questions):
        if len(agents_by_company) == 1:
            pooled_agent = next(iter(agents_by_company.values()))
        else:
            pooled_agent = _safe_pool_memories(
                repo_root, list(agents_by_company.values())
            )

    ordered_results: List[Dict[str, Any]] = []
    newly_answered = 0
    for idx, q in enumerate(questions, start=1):
        if q.question_id in existing:
            ordered_results.append(existing[q.question_id])
            continue

        if pooled:
            target_agent = pooled_agent
        else:
            targets = match_question_companies(q, catalog)
            if len(targets) == 1 and targets[0] in agents_by_company:
                target_agent = agents_by_company[targets[0]]
            else:
                target_agent = pooled_agent

        prediction, keywords, raw_context = answer_ect_question(
            repo_root=repo_root,
            agent=target_agent,
            question=q.question,
            temperature=temperature,
        )
        row = {
            "question_id": q.question_id,
            "split": q.split,
            "question": q.question,
            "reference": q.answer,
            "prediction": prediction,
            "query_keywords": keywords,
            "question_type": q.question_type,
            "reasoning_type": q.reasoning_type,
            "num_hops": q.num_hops,
            "is_unanswerable": q.is_unanswerable,
            "evidence_companies": list(q.evidence_companies),
            "evidence_years": list(q.evidence_years),
            "context_chars": len(raw_context),
        }
        ordered_results.append(row)
        existing[q.question_id] = row
        newly_answered += 1

        if newly_answered % save_every == 0:
            _atomic_write_json(output_path, list(existing.values()))
            print(f"  [QA] {idx}/{len(questions)} processed (saved to {output_path.name})")

    _atomic_write_json(output_path, ordered_results)
    print(f"[QA done] Saved {len(ordered_results)} predictions to {output_path}")
    return ordered_results


# ---------------------------------------------------------------------------
# Evaluation reusing a_mem/utils.py
# ---------------------------------------------------------------------------


def is_unanswerable_prediction(prediction: str) -> int:
    """Return 1 if the prediction abstains / flags the question unanswerable."""
    text = str(prediction or "").strip().lower()
    return int(any(phrase in text for phrase in UNANSWERABLE_PHRASES))


def _mean_dict(metric_rows: Sequence[Dict[str, float]]) -> Dict[str, float]:
    """Compute mean of each numeric metric across rows."""
    if not metric_rows:
        return {}
    buckets: Dict[str, List[float]] = defaultdict(list)
    for row in metric_rows:
        for key, value in row.items():
            buckets[key].append(float(value))
    return {k: sum(vals) / len(vals) for k, vals in buckets.items()}


def evaluate_predictions(
    repo_root: Path,
    predictions: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Score predictions with `a_mem/utils.py::calculate_metrics` + abstention.

    Run this *after* stopping vLLM on Colab so BERTScore has ample GPU VRAM.
    """
    ensure_amem_on_path(repo_root)
    from utils import calculate_metrics

    scored_rows: List[Dict[str, Any]] = []
    answerable_metrics: List[Dict[str, float]] = []
    unanswerable_flags: List[int] = []
    false_abstentions: List[int] = []
    by_qtype: Dict[str, List[Dict[str, float]]] = defaultdict(list)
    by_rtype: Dict[str, List[Dict[str, float]]] = defaultdict(list)

    for row in predictions:
        metrics = calculate_metrics(row["prediction"], row["reference"])
        abstained = is_unanswerable_prediction(row["prediction"])
        if row["is_unanswerable"]:
            metrics["unanswerable_acc"] = float(abstained)
            unanswerable_flags.append(abstained)
        else:
            metrics["false_abstention"] = float(abstained)
            answerable_metrics.append(metrics)
            false_abstentions.append(abstained)

        by_qtype[row["question_type"]].append(metrics)
        by_rtype[row["reasoning_type"]].append(metrics)
        scored_rows.append({**row, "metrics": metrics})

    return {
        "total_questions": len(scored_rows),
        "answerable_count": len(answerable_metrics),
        "unanswerable_count": len(unanswerable_flags),
        "overall_all": _mean_dict([r["metrics"] for r in scored_rows]),
        "overall_answerable": _mean_dict(answerable_metrics),
        "unanswerable_accuracy": (
            sum(unanswerable_flags) / len(unanswerable_flags)
            if unanswerable_flags
            else None
        ),
        "false_abstention_rate": (
            sum(false_abstentions) / len(false_abstentions)
            if false_abstentions
            else None
        ),
        "by_question_type": {k: _mean_dict(v) for k, v in sorted(by_qtype.items())},
        "by_reasoning_type": {k: _mean_dict(v) for k, v in sorted(by_rtype.items())},
        "scored_predictions": scored_rows,
    }


# ---------------------------------------------------------------------------
# Plotting (styled to match plots/reproduction/plot_table1.py)
# ---------------------------------------------------------------------------

_QTYPE_LABELS: Dict[str, str] = {
    "multi-time query": "Multi-Time",
    "relative-time query": "Relative-Time",
    "single-time query|multi-keywords": "Single-Time\n(Keywords)",
    "single-time query|multi-companies": "Single-Time\n(Companies)",
}

_RTYPE_LABELS: Dict[str, str] = {
    "comparison": "Comparison",
    "enumeration": "Enumeration",
    "unanswerable|out-of-scope": "Unanswerable\n(Out-of-Scope)",
    "unanswerable|nonfact": "Unanswerable\n(Non-Fact)",
}


def plot_ect_qa_f1_bleu1(
    stage1_eval: Dict[str, Any],
    stage2_eval: Dict[str, Any],
    model_label: str,
    output_path: Path,
) -> Path:
    """Plot F1 and BLEU-1 (x100) by category, matching `table1_ours_vs_paper.png`."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    stage1_color = "#257de0"  # blue (matches plot_table1.py OURS)
    stage2_color = "#f47230"  # orange (matches plot_table1.py PAPER)
    surface = "#ffffff"
    text_1 = "#191919"
    text_2 = "#666666"
    grid = "#e8e8e8"
    axis_color = "#cccccc"

    qtype_keys = sorted(
        set(stage1_eval["by_question_type"]) | set(stage2_eval["by_question_type"])
    )
    rtype_keys = sorted(
        set(stage1_eval["by_reasoning_type"]) | set(stage2_eval["by_reasoning_type"])
    )
    panels = [
        ("By Question Type", "by_question_type", qtype_keys, _QTYPE_LABELS),
        ("By Reasoning Type", "by_reasoning_type", rtype_keys, _RTYPE_LABELS),
    ]
    metrics = [("F1", "f1"), ("BLEU-1", "bleu1")]

    fig, axes = plt.subplots(
        len(metrics),
        len(panels),
        figsize=(11.0, 7.0),
        squeeze=False,
        facecolor=surface,
    )
    width = 0.36

    for r, (metric_label, metric_key) in enumerate(metrics):
        row_vals = []
        for _, bucket_key, keys, _ in panels:
            for ev in (stage1_eval, stage2_eval):
                for k in keys:
                    row_vals.append(ev[bucket_key].get(k, {}).get(metric_key, 0.0) * 100)
        row_max = max(max(row_vals, default=0.0), 10.0)

        for c, (panel_title, bucket_key, keys, label_map) in enumerate(panels):
            ax = axes[r][c]
            ax.set_facecolor(surface)
            ax.yaxis.grid(True, color=grid, linewidth=0.8)
            ax.set_axisbelow(True)
            ax.xaxis.grid(False)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(axis_color)
                ax.spines[side].set_linewidth(0.8)
            ax.tick_params(colors=text_2, labelsize=9, length=0)

            xs = list(range(len(keys)))
            s1_vals = [
                stage1_eval[bucket_key].get(k, {}).get(metric_key, 0.0) * 100
                for k in keys
            ]
            s2_vals = [
                stage2_eval[bucket_key].get(k, {}).get(metric_key, 0.0) * 100
                for k in keys
            ]

            bars1 = ax.bar(
                [x - width / 2 - 0.01 for x in xs],
                s1_vals,
                width,
                color=stage1_color,
                linewidth=0,
                zorder=3,
            )
            bars2 = ax.bar(
                [x + width / 2 + 0.01 for x in xs],
                s2_vals,
                width,
                color=stage2_color,
                linewidth=0,
                zorder=3,
            )

            for bar in (*bars1, *bars2):
                h = bar.get_height()
                ax.annotate(
                    f"{h:.1f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    color=text_2,
                )

            ax.set_xticks(xs)
            ax.set_xticklabels([label_map.get(k, k) for k in keys], fontsize=8.5)
            ax.set_ylim(0, min(112.0, row_max * 1.18))
            if c == 0:
                ax.set_ylabel(metric_label, fontsize=10, color=text_1)
            if r == 0:
                ax.set_title(panel_title, fontsize=11, color=text_1, pad=10)

    fig.legend(
        handles=[
            Patch(facecolor=stage1_color, label="Stage 1 (2020-2023)"),
            Patch(facecolor=stage2_color, label="Stage 2 (+2024)"),
        ],
        loc="upper right",
        bbox_to_anchor=(0.99, 0.985),
        frameon=False,
        fontsize=9,
        labelcolor=text_2,
        ncols=2,
    )
    fig.suptitle(
        f"A-Mem on ECT-QA ({model_label}): F1 and BLEU-1 by category",
        fontsize=13,
        color=text_1,
        x=0.015,
        ha="left",
        y=0.975,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, facecolor=surface)
    plt.close(fig)
    return output_path
