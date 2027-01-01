"""Adaptive-k retrieval extension for the A-MEM reproduction on LoCoMo.

Implements Algorithm 1 (Largest Similarity Gap) and Section 3 (buffer B and
top-90% search restriction) from:
    Taguchi et al., "Efficient Context Selection for Long-Context QA:
    No Tuning, No Iteration, Just Adaptive-k" (EMNLP 2025).
    https://aclanthology.org/2025.emnlp-main.1017.pdf

All upstream A-MEM files under `a_mem/` are reused unmodified; only query-time
retrieval is varied across configurations.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import re
import signal
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

LOCOMO_CATEGORIES: Dict[int, str] = {
    1: "MultiHop",
    2: "Temporal",
    3: "OpenDom",
    4: "SingleHop",
    5: "Advers",
}

ALLOW_CATEGORIES: Tuple[int, ...] = (1, 2, 3, 4, 5)


@dataclass(frozen=True)
class RetrievalConfig:
    """Query-time retrieval configuration for A-MEM evaluation."""

    name: str
    label: str
    mode: Literal["fixed", "adaptive"]
    fixed_k: int = 10
    buffer: int = 0
    search_ratio: float = 1.0


def default_configurations(
    fixed_k: int = 10,
    buffer: int = 5,
    search_ratio: float = 0.9,
) -> List[RetrievalConfig]:
    """Return the three experimental configurations to compare."""
    pct = int(round(search_ratio * 100))
    return [
        RetrievalConfig(
            name="fixed_k",
            label=f"Original A-MEM (fixed k={fixed_k})",
            mode="fixed",
            fixed_k=fixed_k,
        ),
        RetrievalConfig(
            name="adaptive_k_no_buffer",
            label="Adaptive-k (no buffer)",
            mode="adaptive",
            buffer=0,
            search_ratio=1.0,
        ),
        RetrievalConfig(
            name="adaptive_k_b5_top90",
            label=f"Adaptive-k (B={buffer}, top {pct}%)",
            mode="adaptive",
            buffer=buffer,
            search_ratio=search_ratio,
        ),
    ]


# ---------------------------------------------------------------------------
# Path and atomic persistence helpers
# ---------------------------------------------------------------------------


def ensure_amem_on_path(repo_root: Path) -> Path:
    """Add `a_mem/` to `sys.path` so unmodified upstream modules can be imported."""
    amem_dir = Path(repo_root).resolve() / "a_mem"
    if not amem_dir.is_dir():
        raise FileNotFoundError(f"a_mem directory not found at {amem_dir}")
    amem_str = str(amem_dir)
    if amem_str not in sys.path:
        sys.path.insert(0, amem_str)
    return amem_dir


def safe_tag(text: str) -> str:
    """Convert a model or config identifier into a filesystem-safe tag."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip()).strip("_")


def atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON atomically so Colab disconnects never leave a corrupt file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    os.replace(tmp_path, path)


def atomic_write_pickle(path: Path, obj: Any) -> None:
    """Write a pickle file atomically for crash-safe checkpointing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "wb") as handle:
        pickle.dump(obj, handle)
    os.replace(tmp_path, path)


# ---------------------------------------------------------------------------
# Core Adaptive-k Algorithm (Algorithm 1 & Section 3, EMNLP 2025)
# ---------------------------------------------------------------------------


def select_adaptive_k(
    sorted_scores: Sequence[float] | np.ndarray,
    buffer: int = 0,
    search_ratio: float = 1.0,
) -> Tuple[int, int]:
    """Select retrieval size k using the Largest Similarity Gap (Algorithm 1).

    Given similarity scores sorted in descending order s_0 >= s_1 >= ... >= s_{N-1}:
      1. Compute consecutive gaps g_i = s_i - s_{i+1} for i = 0, ..., N - 2.
      2. If `search_ratio < 1.0`, restrict the search to the top `search_ratio`
         fraction of sorted documents (Section 3: top 90% avoids tail noise).
      3. Find i* = argmax_i(g_i); set k_raw = i* + 1 (keep top k_raw items).
      4. Add fixed buffer B and clamp to [1, N]: k = min(k_raw + B, N).

    Args:
        sorted_scores: 1D sequence of similarity scores in descending order.
        buffer: Fixed buffer size B added after the largest gap.
        search_ratio: Fraction of top sorted documents to search in (0, 1].

    Returns:
        Tuple `(selected_k, k_raw)` where `k_raw` is the cutoff before buffer.
    """
    scores = np.asarray(sorted_scores, dtype=np.float64)
    n = scores.shape[0]
    if n == 0:
        return 0, 0
    if n == 1:
        return 1, 1
    if buffer < 0:
        raise ValueError(f"buffer must be >= 0, got {buffer}")
    if not (0.0 < search_ratio <= 1.0):
        raise ValueError(f"search_ratio must be in (0, 1], got {search_ratio}")

    gaps = scores[:-1] - scores[1:]
    if search_ratio < 1.0:
        # Top `search_ratio` of N candidates has int(n * search_ratio) items,
        # giving int(n * search_ratio) - 1 consecutive gaps within that prefix.
        gap_limit = max(1, min(len(gaps), int(n * search_ratio) - 1))
        search_gaps = gaps[:gap_limit]
    else:
        search_gaps = gaps

    k_raw = int(np.argmax(search_gaps)) + 1
    selected_k = min(k_raw + buffer, n)
    return selected_k, k_raw


def format_retrieved_memories(
    memories: Dict[str, Any],
    indices: Sequence[int],
    neighbor_limit: int,
    valid_link_fn: Callable[[Any, int], bool],
) -> Tuple[str, int]:
    """Format retrieved memories and linked neighbors identically to A-MEM.

    Matches `RobustAgenticMemorySystem.find_related_memories_raw` in
    `a_mem/memory_layer_robust.py` verbatim so prompts stay identical.

    Returns:
        Tuple `(memory_str, total_blocks)` where `total_blocks` counts seed
        memories plus expanded linked neighbors.
    """
    if not memories or len(indices) == 0:
        return "", 0

    all_memories = list(memories.values())
    n_memories = len(all_memories)
    parts: List[str] = []
    total_blocks = 0

    for idx in indices:
        note = all_memories[idx]
        parts.append(
            "talk start time:" + note.timestamp
            + "memory content: " + note.content
            + "memory context: " + note.context
            + "memory keywords: " + str(note.keywords)
            + "memory tags: " + str(note.tags) + "\n"
        )
        total_blocks += 1

        expanded = 0
        for neighbor in note.links:
            if not valid_link_fn(neighbor, n_memories):
                continue
            nb_note = all_memories[neighbor]
            parts.append(
                "talk start time:" + nb_note.timestamp
                + "memory content: " + nb_note.content
                + "memory context: " + nb_note.context
                + "memory keywords: " + str(nb_note.keywords)
                + "memory tags: " + str(nb_note.tags) + "\n"
            )
            total_blocks += 1
            if expanded >= neighbor_limit:
                break
            expanded += 1

    return "".join(parts), total_blocks


def retrieve_memories(
    memory_system: Any,
    query: str,
    config: RetrievalConfig,
    valid_link_fn: Callable[[Any, int], bool],
) -> Dict[str, Any]:
    """Run query-time retrieval using existing A-MEM embeddings and retriever.

    Computes cosine similarity identically to `SimpleEmbeddingRetriever.search`
    in `a_mem/memory_layer.py`, then selects either fixed `k` or Adaptive-k.
    """
    t0 = time.perf_counter()
    retriever = memory_system.retriever
    if not memory_system.memories or not retriever.corpus or retriever.embeddings is None:
        return {
            "context": "",
            "retrieved_k": 0,
            "k_raw": 0,
            "expanded_memories": 0,
            "indices": [],
            "retrieval_latency_s": time.perf_counter() - t0,
        }

    query_embedding = retriever.model.encode([query])[0]
    similarities = cosine_similarity([query_embedding], retriever.embeddings)[0]
    order = np.argsort(similarities)[::-1]
    sorted_scores = similarities[order]
    n_candidates = len(sorted_scores)

    if config.mode == "fixed":
        selected_k = min(max(1, config.fixed_k), n_candidates)
        k_raw = selected_k
    elif config.mode == "adaptive":
        selected_k, k_raw = select_adaptive_k(
            sorted_scores,
            buffer=config.buffer,
            search_ratio=config.search_ratio,
        )
    else:
        raise ValueError(f"Unsupported retrieval mode: {config.mode!r}")

    top_indices = order[:selected_k].tolist()
    context, expanded_memories = format_retrieved_memories(
        memory_system.memories,
        top_indices,
        neighbor_limit=selected_k,
        valid_link_fn=valid_link_fn,
    )
    elapsed = time.perf_counter() - t0

    return {
        "context": context,
        "retrieved_k": selected_k,
        "k_raw": k_raw,
        "expanded_memories": expanded_memories,
        "indices": top_indices,
        "retrieval_latency_s": elapsed,
    }


# ---------------------------------------------------------------------------
# Token counting, QA prompting, and scoring (reusing upstream A-MEM)
# ---------------------------------------------------------------------------


def _read_hf_token_from_env_file(env_path: Path) -> Optional[str]:
    if not env_path.is_file():
        return None
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        key, val = line.split("=", 1)
        if key.strip() in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
            val = val.strip().strip('"').strip("'")
            if val:
                return val
    return None


def configure_hf_token(
    repo_root: Optional[Path] = None,
    token: Optional[str] = None,
    required: bool = False,
    work_dir: Optional[Path] = None,
) -> Optional[str]:
    """Resolve a Hugging Face token and export it for transformers and vLLM.

    Lookup order:
      1. Explicit `token` argument.
      2. `HF_TOKEN` or `HUGGING_FACE_HUB_TOKEN` in `os.environ`.
      3. `.env` file in `work_dir` (e.g. Google Drive) or `repo_root`.
      4. Cached Hugging Face Hub token (`huggingface_hub.get_token()`).
      5. Google Colab Secrets (`google.colab.userdata.get("HF_TOKEN")`).

    Exports both `HF_TOKEN` and `HUGGING_FACE_HUB_TOKEN` into `os.environ` so
    child processes (including the vLLM server) authenticate automatically.
    """
    resolved = (token or "").strip() or None
    if not resolved:
        resolved = (
            os.environ.get("HF_TOKEN")
            or os.environ.get("HUGGING_FACE_HUB_TOKEN")
            or ""
        ).strip() or None

    if not resolved:
        for base_dir in (work_dir, repo_root):
            if base_dir is None:
                continue
            resolved = _read_hf_token_from_env_file(Path(base_dir).resolve() / ".env")
            if resolved:
                break

    if not resolved:
        try:
            from huggingface_hub import get_token as hf_get_token

            cached = hf_get_token()
            if cached and str(cached).strip():
                resolved = str(cached).strip()
        except Exception:
            pass

    if not resolved and "google.colab" in sys.modules:
        try:
            from google.colab import userdata

            secret = userdata.get("HF_TOKEN")
            if secret and str(secret).strip():
                resolved = str(secret).strip()
        except Exception:
            pass

    if resolved:
        os.environ["HF_TOKEN"] = resolved
        os.environ["HUGGING_FACE_HUB_TOKEN"] = resolved
        return resolved

    if required:
        raise RuntimeError(
            "Hugging Face token (HF_TOKEN) is required for gated models such as "
            "meta-llama/Llama-3.2-1B-Instruct. Set os.environ['HF_TOKEN'], put "
            "HF_TOKEN=... in WORK_DIR/.env (Google Drive) or REPO_ROOT/.env, "
            "enter it at the prompt, or add HF_TOKEN to Colab Secrets (Colab web UI only)."
        )
    return None


def verify_hf_model_access(
    model_name: str,
    token: Optional[str] = None,
) -> None:
    """Verify Hugging Face Hub access to `model_name` before launching vLLM."""
    resolved_token = (
        token
        or os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or None
    )
    try:
        from huggingface_hub import HfApi, hf_hub_url
    except ImportError:
        return

    api = HfApi(token=resolved_token)
    try:
        info = api.model_info(model_name, token=resolved_token)
        # model_info() succeeds on public metadata even when gated file access is denied,
        # so probe config.json metadata to verify actual gated repo authorization.
        if getattr(info, "gated", False):
            if not resolved_token:
                raise RuntimeError(
                    f"Model '{model_name}' is gated on Hugging Face, but HF_TOKEN is not set. "
                    "Set HF_TOKEN via WORK_DIR/.env, os.environ, or Colab Secrets before starting vLLM."
                )
            api.get_hf_file_metadata(
                hf_hub_url(model_name, filename="config.json"),
                token=resolved_token,
            )
    except RuntimeError:
        raise
    except Exception as exc:
        msg = str(exc)
        if any(code in msg for code in ("401", "403", "GatedRepoError", "Unauthorized")):
            raise RuntimeError(
                f"Cannot access gated Hugging Face model '{model_name}'. "
                f"1) Request and wait for approval at https://huggingface.co/{model_name} "
                "(page must say 'You have been granted access'), "
                "2) use a HF 'Read' token (or enable 'Read access to contents of all public "
                "gated repos you can access' on a Fine-grained token), and "
                "3) update HF_TOKEN in WORK_DIR/.env or os.environ. "
                f"Original error: {exc}"
            ) from exc
        raise


def make_token_counter(model_name: str) -> Callable[[str], int]:
    """Create a fast input-token counter using the model tokenizer when available."""
    try:
        from transformers import AutoTokenizer

        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        tokenizer = AutoTokenizer.from_pretrained(model_name, token=token)
        return lambda text: len(tokenizer.encode(text, add_special_tokens=False))
    except Exception:
        pass

    try:
        import tiktoken

        try:
            enc = tiktoken.encoding_for_model(model_name)
        except KeyError:
            enc = tiktoken.get_encoding("cl100k_base")
        return lambda text: len(enc.encode(text))
    except Exception:
        pass

    return lambda text: len(text.split())


def build_qa_prompt(
    question: str,
    category: int,
    answer: Optional[str],
    context: str,
    temperature_c5: float = 0.5,
    rng: Optional[random.Random] = None,
) -> Tuple[str, float]:
    """Build the exact category-specific QA prompt from `test_advanced_robust.py`."""
    assert category in ALLOW_CATEGORIES, f"Unexpected LoCoMo category: {category}"

    if category == 5:
        if (rng or random).random() < 0.5:
            opt_a, opt_b = "Not mentioned in the conversation", answer
        else:
            opt_a, opt_b = answer, "Not mentioned in the conversation"
        prompt = (
            f"Based on the context: {context}, answer the following question. {question}\n\n"
            f"Select the correct answer: {opt_a} or {opt_b}  Short answer:"
        )
        return prompt, temperature_c5

    if category == 2:
        prompt = (
            f"Based on the context: {context}, answer the following question. "
            f"Use DATE of CONVERSATION to answer with an approximate date.\n"
            f"Please generate the shortest possible answer, using words from the "
            f"conversation where possible, and avoid using any subjects.\n\n"
            f"Question: {question} Short answer:"
        )
        return prompt, 0.7

    prompt = (
        f"Based on the context: {context}, write an answer in the form of a short "
        f"phrase for the following question. Answer with exact words from the "
        f"context whenever possible.\n\n"
        f"Question: {question} Short answer:"
    )
    return prompt, 0.7


def score_qa_prediction(
    repo_root: Path,
    prediction: str,
    qa: Any,
    legacy_c5_reference: bool = False,
    full_metrics: bool = False,
) -> Tuple[str, Dict[str, float]]:
    """Score one prediction using upstream `a_mem/utils.py` metrics.

    By default computes Exact Match, F1, BLEU-1 (and `adversarial_correct` for
    Category 5) using `simple_tokenize`, `calculate_bleu_scores`, and
    `is_not_mentioned` from `a_mem/utils.py` — mathematically identical to
    `score_prediction` without loading BERTScore per question. Set
    `full_metrics=True` to invoke upstream `score_prediction` directly.
    """
    ensure_amem_on_path(repo_root)
    from utils import (
        calculate_bleu_scores,
        is_not_mentioned,
        score_prediction,
        simple_tokenize,
    )

    if full_metrics:
        return score_prediction(prediction, qa, legacy_c5_reference)

    reference = qa.reference(legacy_c5_reference)
    pred_clean = str(prediction).strip() if prediction else ""
    ref_clean = str(reference).strip() if reference else ""

    if not pred_clean or not ref_clean:
        metrics: Dict[str, float] = {
            "exact_match": 0.0,
            "f1": 0.0,
            "bleu1": 0.0,
        }
    else:
        exact_match = float(int(pred_clean.lower() == ref_clean.lower()))
        pred_tokens = set(simple_tokenize(pred_clean))
        ref_tokens = set(simple_tokenize(ref_clean))
        common = pred_tokens & ref_tokens
        if not pred_tokens or not ref_tokens or not common:
            f1 = 0.0
        else:
            precision = len(common) / len(pred_tokens)
            recall = len(common) / len(ref_tokens)
            f1 = 2.0 * precision * recall / (precision + recall)
        bleu1 = float(calculate_bleu_scores(pred_clean, ref_clean)["bleu1"])
        metrics = {
            "exact_match": exact_match,
            "f1": f1,
            "bleu1": bleu1,
        }

    if qa.category == 5:
        metrics["adversarial_correct"] = float(
            is_not_mentioned(prediction, qa.adversarial_answer)
        )
    return reference, metrics


# ---------------------------------------------------------------------------
# vLLM server lifecycle helpers (for Colab GPU)
# ---------------------------------------------------------------------------


def get_vllm_server_info(port: int) -> Dict[str, Optional[int]]:
    """Return `{model_id: max_model_len}` from a running vLLM server, or `{}`."""
    try:
        with urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as resp:
            if resp.status != 200:
                return {}
            payload = json.loads(resp.read().decode("utf-8"))
        return {
            item["id"]: item.get("max_model_len")
            for item in payload.get("data", [])
            if "id" in item
        }
    except Exception:
        return {}


def _is_vllm_serving_model(
    port: int,
    model: str,
    min_model_len: Optional[int] = None,
) -> bool:
    """Return True if vLLM on `port` serves `model` with at least `min_model_len`."""
    served = get_vllm_server_info(port)
    if model not in served:
        return False
    if min_model_len is not None:
        live_len = served[model]
        if live_len is not None and int(live_len) < min_model_len:
            return False
    return True


def start_vllm_server(
    model: str,
    port: int = 30000,
    max_model_len: int = 8192,
    gpu_memory_utilization: float = 0.75,
    dtype: str = "float16",
    log_path: Optional[Path] = None,
    timeout_seconds: int = 300,
) -> Optional[subprocess.Popen]:
    """Start a local vLLM OpenAI-compatible server and wait until ready."""
    if _is_vllm_serving_model(port, model, min_model_len=max_model_len):
        live_len = get_vllm_server_info(port).get(model)
        print(
            f"Reusing already-running vLLM server for {model} on port {port} "
            f"(max_model_len={live_len})."
        )
        return None

    # Stop any stale server on the same port (e.g. another model or smaller max_model_len).
    if get_vllm_server_info(port):
        print(
            f"Restarting vLLM server on port {port} to match model={model} "
            f"and max_model_len={max_model_len}."
        )
        stop_vllm_server(None, port=port)
        stop_deadline = time.time() + 15
        while time.time() < stop_deadline and get_vllm_server_info(port):
            time.sleep(1)
        time.sleep(2)

    log_handle = (
        open(log_path, "w", encoding="utf-8") if log_path is not None else None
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
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=log_handle if log_handle is not None else subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    finally:
        if log_handle is not None:
            log_handle.close()

    health_url = f"http://127.0.0.1:{port}/v1/models"
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = ""
            if log_path is not None and Path(log_path).exists():
                lines = Path(log_path).read_text(encoding="utf-8", errors="replace").splitlines()
                tail = "\n--- vLLM log tail ---\n" + "\n".join(lines[-30:])
            raise RuntimeError(
                f"vLLM server exited prematurely (code {proc.returncode}). "
                f"Check log: {log_path}{tail}"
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
    """Terminate the vLLM server process group cleanly."""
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
# Memory cache loading / checkpointed building (upstream-compatible format)
# ---------------------------------------------------------------------------


def default_upstream_cache_dir(
    repo_root: Path,
    backend: str,
    model: str,
    refresh_index: bool = False,
) -> Path:
    """Return the exact cache directory path used by `a_mem/test_advanced_robust.py`."""
    suffix = "_refresh" if refresh_index else ""
    return Path(repo_root).resolve() / "a_mem" / f"cached_memories_robust_{backend}_{model}{suffix}"


def _sample_cache_paths(cache_dir: Path, sample_idx: int) -> Tuple[Path, Path, Path]:
    return (
        cache_dir / f"memory_cache_sample_{sample_idx}.pkl",
        cache_dir / f"retriever_cache_sample_{sample_idx}.pkl",
        cache_dir / f"retriever_cache_embeddings_sample_{sample_idx}.npy",
    )


def _partial_cache_paths(cache_dir: Path, sample_idx: int) -> Tuple[Path, Path, Path]:
    return (
        cache_dir / f"memory_cache_sample_{sample_idx}_partial.pkl",
        cache_dir / f"retriever_cache_sample_{sample_idx}_partial.pkl",
        cache_dir / f"retriever_cache_embeddings_sample_{sample_idx}_partial.npy",
    )


def _load_sample_into_agent(
    agent: Any,
    mem_path: Path,
    ret_path: Path,
    emb_path: Path,
) -> None:
    """Load cached memories and embeddings into an existing agent without reloading SBERT."""
    with open(mem_path, "rb") as handle:
        agent.memory_system.memories = pickle.load(handle)

    if ret_path.exists() and emb_path.exists():
        agent.memory_system.retriever = agent.memory_system.retriever.load(
            str(ret_path), str(emb_path)
        )
    else:
        agent.memory_system.consolidate_memories()


def load_or_build_sample_memory(
    repo_root: Path,
    agent: Any,
    sample_idx: int,
    sample: Any,
    cache_dir: Path,
    fallback_cache_dirs: Sequence[Path] = (),
    checkpoint_every: int = 50,
) -> bool:
    """Load cached A-MEM memories for `sample_idx` or build with checkpointing.

    Reuses exact upstream cache files (`memory_cache_sample_N.pkl`,
    `retriever_cache_sample_N.pkl`, `retriever_cache_embeddings_sample_N.npy`)
    from `cache_dir` or any directory in `fallback_cache_dirs`.

    Returns:
        True if loaded from cache, False if newly built.
    """
    ensure_amem_on_path(repo_root)
    from memory_layer import cache_is_current, mark_cache

    cache_dir.mkdir(parents=True, exist_ok=True)
    for candidate_dir in (cache_dir, *fallback_cache_dirs):
        mem_path, ret_path, emb_path = _sample_cache_paths(Path(candidate_dir), sample_idx)
        if mem_path.exists():
            _load_sample_into_agent(agent, mem_path, ret_path, emb_path)
            if not cache_is_current(str(mem_path)):
                print(
                    f"[warn] Sample {sample_idx} cache at {mem_path} has an older "
                    "MEMORY_VERSION."
                )
            print(
                f"[cache hit] Sample {sample_idx}: loaded "
                f"{len(agent.memory_system.memories)} memories from {candidate_dir}"
            )
            return True

    # Reset agent memory state cleanly before building or resuming.
    agent.memory_system.memories = {}
    agent.memory_system.evo_cnt = 0
    agent.memory_system.retriever.corpus = []
    agent.memory_system.retriever.embeddings = None
    agent.memory_system.retriever.document_ids = {}

    turns: List[Tuple[str, str]] = []
    for _, session in sample.conversation.sessions.items():
        for turn in session.turns:
            turn_text = "Speaker " + turn.speaker + "says : " + turn.text
            turns.append((turn_text, session.date_time))

    p_mem, p_ret, p_emb = _partial_cache_paths(cache_dir, sample_idx)
    start_idx = 0
    if p_mem.exists():
        _load_sample_into_agent(agent, p_mem, p_ret, p_emb)
        start_idx = len(agent.memory_system.memories)
        print(
            f"[resume build] Sample {sample_idx}: resuming from turn "
            f"{start_idx}/{len(turns)}"
        )
    else:
        print(
            f"[build] Sample {sample_idx}: building memories for {len(turns)} turns..."
        )

    t0 = time.time()
    for step, (turn_text, turn_dt) in enumerate(turns[start_idx:], start=start_idx + 1):
        agent.add_memory(turn_text, time=turn_dt)
        if checkpoint_every > 0 and step % checkpoint_every == 0 and step < len(turns):
            atomic_write_pickle(p_mem, agent.memory_system.memories)
            agent.memory_system.retriever.save(str(p_ret), str(p_emb))
            print(
                f"  [Sample {sample_idx}] {step}/{len(turns)} turns checkpointed "
                f"({time.time() - t0:.0f}s)"
            )

    mem_path, ret_path, emb_path = _sample_cache_paths(cache_dir, sample_idx)
    atomic_write_pickle(mem_path, agent.memory_system.memories)
    agent.memory_system.retriever.save(str(ret_path), str(emb_path))
    mark_cache(str(mem_path))

    for leftover in (p_mem, p_ret, p_emb):
        if leftover.exists():
            leftover.unlink()

    print(
        f"[cached] Sample {sample_idx}: saved {len(agent.memory_system.memories)} "
        f"memories ({time.time() - t0:.1f}s)"
    )
    return False


# ---------------------------------------------------------------------------
# Question answering and checkpointed experiment execution
# ---------------------------------------------------------------------------


def truncate_context_to_budget(
    raw_context: str,
    build_prompt_fn: Callable[[str], str],
    token_counter: Callable[[str], int],
    max_input_tokens: int,
) -> Tuple[str, str, int, bool]:
    """Ensure the formatted QA prompt fits within `max_input_tokens`.

    Drops trailing (lowest-ranked) memory lines via binary search only when the
    prompt exceeds the model's context budget, avoiding HTTP 400 failures.

    Returns:
        Tuple `(context, user_prompt, input_tokens, was_truncated)`.
    """
    prompt = build_prompt_fn(raw_context)
    n_tokens = int(token_counter(prompt))
    if n_tokens <= max_input_tokens:
        return raw_context, prompt, n_tokens, False

    lines = raw_context.splitlines(keepends=True)
    lo, hi = 0, len(lines)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        candidate_prompt = build_prompt_fn("".join(lines[:mid]))
        if int(token_counter(candidate_prompt)) <= max_input_tokens:
            lo = mid
        else:
            hi = mid - 1

    trimmed_context = "".join(lines[:lo])
    trimmed_prompt = build_prompt_fn(trimmed_context)
    trimmed_tokens = int(token_counter(trimmed_prompt))

    # Fallback if even a single memory line exceeded the budget.
    if trimmed_tokens > max_input_tokens and raw_context:
        lo_c, hi_c = 0, len(raw_context)
        while lo_c < hi_c:
            mid = (lo_c + hi_c + 1) // 2
            if int(token_counter(build_prompt_fn(raw_context[:mid]))) <= max_input_tokens:
                lo_c = mid
            else:
                hi_c = mid - 1
        trimmed_context = raw_context[:lo_c]
        trimmed_prompt = build_prompt_fn(trimmed_context)
        trimmed_tokens = int(token_counter(trimmed_prompt))

    return trimmed_context, trimmed_prompt, trimmed_tokens, True


def answer_question_with_config(
    repo_root: Path,
    agent: Any,
    qa: Any,
    config: RetrievalConfig,
    seed: int,
    sample_idx: int,
    qa_idx: int,
    token_counter: Callable[[str], int],
    temperature_c5: float = 0.5,
    legacy_c5_reference: bool = False,
    full_metrics: bool = False,
    max_input_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    """Answer one LoCoMo QA item under `config` and collect all evaluation metrics."""
    ensure_amem_on_path(repo_root)
    from llm_text_parsers import parse_plain_text_answer
    from memory_layer import FAILURES, valid_link

    t_total_start = time.perf_counter()

    # 1. Query keyword generation (identical to RobustAdvancedMemAgent)
    keywords = agent.generate_query_llm(qa.question)

    # 2. Query-time retrieval (ONLY component modified across configurations)
    retrieval = retrieve_memories(
        agent.memory_system,
        query=keywords,
        config=config,
        valid_link_fn=valid_link,
    )
    raw_context = retrieval["context"]

    # 3. Category-specific prompt construction (identical to RobustAdvancedMemAgent)
    rng = random.Random(f"{seed}:{sample_idx}:{qa_idx}")
    # Preserve deterministic option order if context truncation re-builds the prompt.
    c5_rng_state = rng.getstate()

    def _build_prompt(ctx: str) -> str:
        rng.setstate(c5_rng_state)
        prompt_text, _ = build_qa_prompt(
            question=qa.question,
            category=int(qa.category),
            answer=qa.final_answer,
            context=ctx,
            temperature_c5=temperature_c5,
            rng=rng,
        )
        return prompt_text

    _, temperature = build_qa_prompt(
        question=qa.question,
        category=int(qa.category),
        answer=qa.final_answer,
        context="",
        temperature_c5=temperature_c5,
        rng=rng,
    )
    untruncated_prompt = _build_prompt(raw_context)
    untruncated_input_tokens = int(token_counter(untruncated_prompt))

    if max_input_tokens is not None and untruncated_input_tokens > max_input_tokens:
        used_context, user_prompt, input_tokens, context_truncated = (
            truncate_context_to_budget(
                raw_context=raw_context,
                build_prompt_fn=_build_prompt,
                token_counter=token_counter,
                max_input_tokens=max_input_tokens,
            )
        )
    else:
        used_context = raw_context
        user_prompt = untruncated_prompt
        input_tokens = untruncated_input_tokens
        context_truncated = False

    context_tokens = int(token_counter(used_context))

    # 4. LLM answer generation
    t_llm_start = time.perf_counter()
    llm_error: Optional[str] = None
    try:
        raw_response = agent.memory_system.llm_controller.llm.get_completion(
            user_prompt,
            temperature=temperature,
        )
        prediction = parse_plain_text_answer(raw_response)
    except Exception as exc:
        FAILURES["answer"] += 1
        llm_error = str(exc)
        prediction = ""
    llm_latency_s = time.perf_counter() - t_llm_start
    total_latency_s = time.perf_counter() - t_total_start

    # 5. Scoring (reusing upstream metrics)
    reference, metrics = score_qa_prediction(
        repo_root=repo_root,
        prediction=prediction,
        qa=qa,
        legacy_c5_reference=legacy_c5_reference,
        full_metrics=full_metrics,
    )

    return {
        "sample_id": sample_idx,
        "qa_idx": qa_idx,
        "category": int(qa.category),
        "category_name": LOCOMO_CATEGORIES.get(int(qa.category), str(qa.category)),
        "question": qa.question,
        "keywords": keywords,
        "prediction": prediction,
        "reference": reference,
        "adversarial_answer": qa.adversarial_answer,
        "retrieved_k": int(retrieval["retrieved_k"]),
        "k_raw": int(retrieval["k_raw"]),
        "expanded_memories": int(retrieval["expanded_memories"]),
        "input_tokens": input_tokens,
        "untruncated_input_tokens": untruncated_input_tokens,
        "context_tokens": context_tokens,
        "context_truncated": context_truncated,
        "latency_s": round(total_latency_s, 6),
        "retrieval_latency_s": round(float(retrieval["retrieval_latency_s"]), 6),
        "llm_latency_s": round(llm_latency_s, 6),
        "llm_error": llm_error,
        "metrics": metrics,
    }


def _load_checkpoint_rows(
    path: Path,
    retry_errors: bool = True,
) -> Dict[Tuple[int, int], Dict[str, Any]]:
    """Load previously saved per-question rows keyed by `(sample_id, qa_idx)`.

    When `retry_errors=True`, rows that previously failed with `llm_error` are
    omitted so resuming re-evaluates only those questions.
    """
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    rows = data.get("individual_results", data) if isinstance(data, dict) else data
    loaded: Dict[Tuple[int, int], Dict[str, Any]] = {}
    dropped_errors = 0
    for row in rows:
        if retry_errors and row.get("llm_error"):
            dropped_errors += 1
            continue
        key = (int(row["sample_id"]), int(row["qa_idx"]))
        loaded[key] = row
    if dropped_errors:
        print(f"[resume] {path.name}: retrying {dropped_errors} previously failed questions.")
    return loaded


def _summarize_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Compute overall and per-category summaries for one configuration."""
    if not rows:
        return {}

    def _stats(subset: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        ks = [r["retrieved_k"] for r in subset]
        toks = [r["input_tokens"] for r in subset]
        lats = [r["latency_s"] for r in subset]
        ems = [r["metrics"]["exact_match"] for r in subset]
        f1s = [r["metrics"]["f1"] for r in subset]
        bleus = [r["metrics"]["bleu1"] for r in subset]
        adv = [
            r["metrics"]["adversarial_correct"]
            for r in subset
            if "adversarial_correct" in r["metrics"]
        ]
        summary = {
            "count": len(subset),
            "exact_match": statistics.mean(ems),
            "f1": statistics.mean(f1s),
            "bleu1": statistics.mean(bleus),
            "avg_k": statistics.mean(ks),
            "std_k": statistics.stdev(ks) if len(ks) > 1 else 0.0,
            "min_k": min(ks),
            "max_k": max(ks),
            "avg_input_tokens": statistics.mean(toks),
            "avg_latency_s": statistics.mean(lats),
            "truncated_contexts": sum(1 for r in subset if r.get("context_truncated")),
            "answer_failures": sum(1 for r in subset if r.get("llm_error")),
        }
        if adv:
            summary["adversarial_correct"] = statistics.mean(adv)
        return summary

    grouped: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[int(row["category"])].append(row)

    out: Dict[str, Dict[str, Any]] = {"overall": _stats(rows)}
    for cat in sorted(grouped.keys()):
        out[f"category_{cat}"] = _stats(grouped[cat])
    return out


def _build_config_result_payload(
    repo_root: Path,
    config: RetrievalConfig,
    rows: List[Dict[str, Any]],
    model: str,
    backend: str,
    dataset_path: str,
    ratio: float,
    seed: int,
    temperature_c5: float,
    legacy_c5_reference: bool,
    completed: bool,
) -> Dict[str, Any]:
    """Assemble the persisted JSON payload for one configuration."""
    ensure_amem_on_path(repo_root)
    from utils import aggregate_metrics

    sorted_rows = sorted(rows, key=lambda r: (int(r["sample_id"]), int(r["qa_idx"])))
    all_metrics = [r["metrics"] for r in sorted_rows]
    all_categories = [int(r["category"]) for r in sorted_rows]
    agg = aggregate_metrics(all_metrics, all_categories) if sorted_rows else {}

    cat_dist: Dict[str, int] = defaultdict(int)
    for cat in all_categories:
        cat_dist[str(cat)] += 1

    return {
        "config": asdict(config),
        "model": model,
        "backend": backend,
        "dataset": str(dataset_path),
        "ratio": ratio,
        "seed": seed,
        "temperature_c5": temperature_c5,
        "legacy_c5_reference": legacy_c5_reference,
        "completed": completed,
        "total_questions": len(sorted_rows),
        "category_distribution": dict(sorted(cat_dist.items())),
        "summary": _summarize_rows(sorted_rows),
        "aggregate_metrics": agg,
        "individual_results": sorted_rows,
    }


def run_adaptive_k_experiments(
    repo_root: Path,
    model: str,
    output_dir: Path,
    cache_dir: Path,
    configs: Optional[Sequence[RetrievalConfig]] = None,
    dataset_path: Optional[Path] = None,
    backend: str = "vllm",
    ratio: float = 1.0,
    seed: int = 42,
    temperature_c5: float = 0.5,
    sglang_host: str = "http://127.0.0.1",
    sglang_port: int = 30000,
    refresh_index: bool = False,
    legacy_c5_reference: bool = False,
    full_metrics: bool = False,
    fallback_cache_dirs: Sequence[Path] = (),
    checkpoint_every_turns: int = 50,
    save_every_questions: int = 10,
    max_input_tokens: Optional[int] = None,
    retry_errors: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Run all retrieval configurations on LoCoMo with full checkpoint/resume.

    Processes one LoCoMo conversation at a time so each conversation's cached
    memory is loaded once and shared across all retrieval configurations, while
    keeping a single `SentenceTransformer` instance in memory.
    """
    ensure_amem_on_path(repo_root)
    from load_dataset import load_locomo_dataset
    from test_advanced_robust import RobustAdvancedMemAgent

    if configs is None:
        configs = default_configurations()
    if dataset_path is None:
        dataset_path = Path(repo_root).resolve() / "a_mem" / "data" / "locomo10.json"

    output_dir = Path(output_dir)
    cache_dir = Path(cache_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    upstream_cache = default_upstream_cache_dir(
        repo_root, backend=backend, model=model, refresh_index=refresh_index
    )
    all_fallbacks = list(fallback_cache_dirs)
    if upstream_cache != cache_dir and upstream_cache not in all_fallbacks:
        all_fallbacks.append(upstream_cache)

    samples = load_locomo_dataset(dataset_path)
    total_samples = len(samples)
    if ratio < 1.0:
        num_samples = max(1, int(total_samples * ratio))
        samples = samples[:num_samples]
        print(f"Using {num_samples}/{total_samples} LoCoMo samples (ratio={ratio}).")

    # Load any existing per-config checkpoints for resume support.
    result_paths: Dict[str, Path] = {
        cfg.name: output_dir / f"results_{cfg.name}.json" for cfg in configs
    }
    rows_by_cfg: Dict[str, Dict[Tuple[int, int], Dict[str, Any]]] = {}
    for cfg in configs:
        existing = _load_checkpoint_rows(
            result_paths[cfg.name], retry_errors=retry_errors
        )
        rows_by_cfg[cfg.name] = existing
        if existing:
            print(f"[resume] {cfg.name}: loaded {len(existing)} completed questions.")

    # Auto-detect live vLLM max_model_len so oversized Adaptive-k prompts stay
    # within both the server context budget and any caller-specified cap
    # (reserving 1000 output + ~150 template tokens).
    if backend == "vllm":
        live_len = get_vllm_server_info(sglang_port).get(model)
        server_budget = (
            int(live_len) - 1150
            if live_len is not None and int(live_len) > 1200
            else None
        )
        if max_input_tokens is None:
            max_input_tokens = server_budget
        elif server_budget is not None:
            max_input_tokens = min(max_input_tokens, server_budget)
        if max_input_tokens is not None:
            print(
                f"Detected vLLM max_model_len={live_len}; "
                f"capping QA prompt input at {max_input_tokens} tokens."
            )

    token_counter = make_token_counter(model)
    agent: Optional[Any] = None

    for sample_idx, sample in enumerate(samples):
        sample_qas = [
            (qa_idx, qa)
            for qa_idx, qa in enumerate(sample.qa)
            if int(qa.category) in ALLOW_CATEGORIES
        ]
        pending_configs = [
            cfg
            for cfg in configs
            if any((sample_idx, qa_idx) not in rows_by_cfg[cfg.name] for qa_idx, _ in sample_qas)
        ]
        if not pending_configs:
            print(f"[skip] Sample {sample_idx + 1}/{len(samples)}: all configs complete.")
            continue

        # Lazily instantiate one shared agent (and one SBERT model) only when needed.
        if agent is None:
            fixed_k = next((c.fixed_k for c in configs if c.mode == "fixed"), 10)
            agent = RobustAdvancedMemAgent(
                model=model,
                backend=backend,
                retrieve_k=fixed_k,
                temperature_c5=temperature_c5,
                sglang_host=sglang_host,
                sglang_port=sglang_port,
                refresh_index=refresh_index,
            )

        load_or_build_sample_memory(
            repo_root=repo_root,
            agent=agent,
            sample_idx=sample_idx,
            sample=sample,
            cache_dir=cache_dir,
            fallback_cache_dirs=all_fallbacks,
            checkpoint_every=checkpoint_every_turns,
        )

        print(
            f"\n=== Sample {sample_idx + 1}/{len(samples)} "
            f"({len(sample_qas)} questions, {len(agent.memory_system.memories)} memories) ==="
        )

        for cfg in pending_configs:
            existing = rows_by_cfg[cfg.name]
            todo = [
                (qa_idx, qa)
                for qa_idx, qa in sample_qas
                if (sample_idx, qa_idx) not in existing
            ]
            print(f"  -> {cfg.label}: running {len(todo)}/{len(sample_qas)} questions")
            t_cfg = time.time()

            for step, (qa_idx, qa) in enumerate(todo, start=1):
                row = answer_question_with_config(
                    repo_root=repo_root,
                    agent=agent,
                    qa=qa,
                    config=cfg,
                    seed=seed,
                    sample_idx=sample_idx,
                    qa_idx=qa_idx,
                    token_counter=token_counter,
                    temperature_c5=temperature_c5,
                    legacy_c5_reference=legacy_c5_reference,
                    full_metrics=full_metrics,
                    max_input_tokens=max_input_tokens,
                )
                existing[(sample_idx, qa_idx)] = row

                if save_every_questions > 0 and step % save_every_questions == 0:
                    payload = _build_config_result_payload(
                        repo_root=repo_root,
                        config=cfg,
                        rows=list(existing.values()),
                        model=model,
                        backend=backend,
                        dataset_path=str(dataset_path),
                        ratio=ratio,
                        seed=seed,
                        temperature_c5=temperature_c5,
                        legacy_c5_reference=legacy_c5_reference,
                        completed=False,
                    )
                    atomic_write_json(result_paths[cfg.name], payload)
                    print(
                        f"     [{cfg.name}] sample {sample_idx + 1}: "
                        f"{step}/{len(todo)} saved ({time.time() - t_cfg:.1f}s)"
                    )

            # Checkpoint at end of each sample.
            payload = _build_config_result_payload(
                repo_root=repo_root,
                config=cfg,
                rows=list(existing.values()),
                model=model,
                backend=backend,
                dataset_path=str(dataset_path),
                ratio=ratio,
                seed=seed,
                temperature_c5=temperature_c5,
                legacy_c5_reference=legacy_c5_reference,
                completed=False,
            )
            atomic_write_json(result_paths[cfg.name], payload)
            print(
                f"  <- {cfg.label}: sample {sample_idx + 1} done "
                f"({time.time() - t_cfg:.1f}s)"
            )

    # Finalize and write completed JSON payloads for every configuration.
    final_results: Dict[str, Dict[str, Any]] = {}
    for cfg in configs:
        payload = _build_config_result_payload(
            repo_root=repo_root,
            config=cfg,
            rows=list(rows_by_cfg[cfg.name].values()),
            model=model,
            backend=backend,
            dataset_path=str(dataset_path),
            ratio=ratio,
            seed=seed,
            temperature_c5=temperature_c5,
            legacy_c5_reference=legacy_c5_reference,
            completed=True,
        )
        atomic_write_json(result_paths[cfg.name], payload)
        final_results[cfg.name] = payload

    return final_results


# ---------------------------------------------------------------------------
# Comparison tables and CSV / JSON export
# ---------------------------------------------------------------------------


def build_comparison_tables(
    results_by_config: Dict[str, Dict[str, Any]],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build overall and per-category comparison DataFrames across configs."""
    overall_rows: List[Dict[str, Any]] = []
    category_rows: List[Dict[str, Any]] = []

    for cfg_name, payload in results_by_config.items():
        label = payload.get("config", {}).get("label", cfg_name)
        summary = payload.get("summary", {})
        overall = summary.get("overall")
        if overall:
            overall_rows.append(
                {
                    "config": label,
                    "n_questions": overall["count"],
                    "exact_match_pct": round(overall["exact_match"] * 100.0, 2),
                    "f1_pct": round(overall["f1"] * 100.0, 2),
                    "bleu1_pct": round(overall["bleu1"] * 100.0, 2),
                    "avg_k": round(overall["avg_k"], 2),
                    "std_k": round(overall["std_k"], 2),
                    "avg_input_tokens": round(overall["avg_input_tokens"], 1),
                    "avg_latency_s": round(overall["avg_latency_s"], 3),
                    "answer_failures": overall["answer_failures"],
                }
            )

    for cat_id in ALLOW_CATEGORIES:
        for cfg_name, payload in results_by_config.items():
            label = payload.get("config", {}).get("label", cfg_name)
            cat_stats = payload.get("summary", {}).get(f"category_{cat_id}")
            if not cat_stats:
                continue
            category_rows.append(
                {
                    "category_id": cat_id,
                    "category": LOCOMO_CATEGORIES[cat_id],
                    "config": label,
                    "n_questions": cat_stats["count"],
                    "exact_match_pct": round(cat_stats["exact_match"] * 100.0, 2),
                    "f1_pct": round(cat_stats["f1"] * 100.0, 2),
                    "bleu1_pct": round(cat_stats["bleu1"] * 100.0, 2),
                    "avg_k": round(cat_stats["avg_k"], 2),
                    "avg_input_tokens": round(cat_stats["avg_input_tokens"], 1),
                    "avg_latency_s": round(cat_stats["avg_latency_s"], 3),
                    "answer_failures": cat_stats["answer_failures"],
                }
            )

    overall_df = pd.DataFrame(overall_rows)
    category_df = pd.DataFrame(category_rows)
    return overall_df, category_df


def save_comparison_outputs(
    results_by_config: Dict[str, Dict[str, Any]],
    output_dir: Path,
) -> Dict[str, Path]:
    """Save overall and per-category comparison tables to CSV and JSON."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    overall_df, category_df = build_comparison_tables(results_by_config)
    overall_csv = output_dir / "comparison_overall.csv"
    category_csv = output_dir / "comparison_by_category.csv"
    summary_json = output_dir / "comparison_summary.json"

    overall_df.to_csv(overall_csv, index=False)
    category_df.to_csv(category_csv, index=False)

    summary_payload = {
        "overall": overall_df.to_dict(orient="records"),
        "by_category": category_df.to_dict(orient="records"),
        "configs": {
            name: {
                "config": payload.get("config"),
                "model": payload.get("model"),
                "backend": payload.get("backend"),
                "total_questions": payload.get("total_questions"),
                "summary": payload.get("summary"),
            }
            for name, payload in results_by_config.items()
        },
    }
    atomic_write_json(summary_json, summary_payload)

    return {
        "overall_csv": overall_csv,
        "category_csv": category_csv,
        "summary_json": summary_json,
    }


def _load_model_tables(results_dir: Path) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """Load overall and per-category comparison tables from a model's results directory."""
    results_dir = Path(results_dir)
    overall_csv = results_dir / "comparison_overall.csv"
    category_csv = results_dir / "comparison_by_category.csv"
    if overall_csv.exists() and category_csv.exists():
        return pd.read_csv(overall_csv), pd.read_csv(category_csv)

    # Fallback: reconstruct from persisted results_<config>.json files.
    result_files = sorted(results_dir.glob("results_*.json"))
    if not result_files:
        return None, None
    results_by_config: Dict[str, Dict[str, Any]] = {}
    for path in result_files:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        cfg_name = payload.get("config", {}).get("name") or path.stem.removeprefix("results_")
        results_by_config[cfg_name] = payload
    return build_comparison_tables(results_by_config)


def build_cross_model_comparison(
    model_results_dirs: Dict[str, Path],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Combine overall and per-category comparison tables across multiple models."""
    overall_frames: List[pd.DataFrame] = []
    category_frames: List[pd.DataFrame] = []

    for model_label, results_dir in model_results_dirs.items():
        overall_df, category_df = _load_model_tables(Path(results_dir))
        if overall_df is None or category_df is None:
            print(f"[skip] No saved results found for {model_label} at {results_dir}")
            continue
        overall_copy = overall_df.copy()
        overall_copy.insert(0, "model", model_label)
        overall_frames.append(overall_copy)

        category_copy = category_df.copy()
        category_copy.insert(0, "model", model_label)
        category_frames.append(category_copy)

    combined_overall = (
        pd.concat(overall_frames, ignore_index=True) if overall_frames else pd.DataFrame()
    )
    combined_category = (
        pd.concat(category_frames, ignore_index=True) if category_frames else pd.DataFrame()
    )
    return combined_overall, combined_category


def save_cross_model_comparison(
    model_results_dirs: Dict[str, Path],
    output_dir: Path,
) -> Dict[str, Path]:
    """Save combined cross-model comparison tables to CSV."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    overall_df, category_df = build_cross_model_comparison(model_results_dirs)
    overall_csv = output_dir / "cross_model_overall.csv"
    category_csv = output_dir / "cross_model_by_category.csv"
    overall_df.to_csv(overall_csv, index=False)
    category_df.to_csv(category_csv, index=False)
    return {
        "overall_csv": overall_csv,
        "category_csv": category_csv,
    }


# ---------------------------------------------------------------------------
# Optional CLI entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Run Adaptive-k comparison from the command line."""
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Compare fixed-k and Adaptive-k retrieval on LoCoMo with A-MEM."
    )
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--backend", type=str, default="vllm")
    parser.add_argument("--fixed_k", type=int, default=10)
    parser.add_argument("--buffer", type=int, default=5)
    parser.add_argument("--search_ratio", type=float, default=0.9)
    parser.add_argument("--ratio", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature_c5", type=float, default=0.5)
    parser.add_argument("--sglang_host", type=str, default="http://127.0.0.1")
    parser.add_argument("--sglang_port", type=int, default=30000)
    parser.add_argument("--legacy_c5_reference", action="store_true")
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=repo_root / "results" / "extension" / "adaptive_k",
    )
    parser.add_argument("--cache_dir", type=Path, default=None)
    args = parser.parse_args()

    cache_dir = args.cache_dir or default_upstream_cache_dir(
        repo_root, backend=args.backend, model=args.model
    )
    configs = default_configurations(
        fixed_k=args.fixed_k,
        buffer=args.buffer,
        search_ratio=args.search_ratio,
    )
    results = run_adaptive_k_experiments(
        repo_root=repo_root,
        model=args.model,
        output_dir=args.output_dir,
        cache_dir=cache_dir,
        configs=configs,
        backend=args.backend,
        ratio=args.ratio,
        seed=args.seed,
        temperature_c5=args.temperature_c5,
        sglang_host=args.sglang_host,
        sglang_port=args.sglang_port,
        legacy_c5_reference=args.legacy_c5_reference,
    )
    overall_df, category_df = build_comparison_tables(results)
    saved = save_comparison_outputs(results, args.output_dir)
    print("\n=== Overall Comparison ===")
    print(overall_df.to_string(index=False))
    print("\n=== By LoCoMo Category ===")
    print(category_df.to_string(index=False))
    print("\nSaved:", {k: str(v) for k, v in saved.items()})


if __name__ == "__main__":
    main()
