"""Build the A-Mem memory of one EverMemBench project, message by message, with the authors' unchanged code.

Saves every 25 messages and resumes from the last save. A memory of 2,500 messages can later grow to 5,000 with a larger
--limit. The state at each finished --limit is kept as project_<P>_n<limit>.pkl.
If the model server stops, this script stops too: A-Mem itself would go on and store notes without analysis.

Usage: python -m extension.evermem.build --project 01 --limit 2500 --model <model> --port 30000 --work_dir <folder>
"""

import argparse
import os
import pickle
import shutil
import sys
import time
from pathlib import Path

import requests

from extension import common  # noqa: F401  (makes a_mem importable)
from extension.evermem.data import load
from memory_layer_robust import FAILURES, RobustAgenticMemorySystem  # noqa: E402

SAVE_EVERY = 25


def save(system, path: Path) -> None:
    state = {"memories": system.memories, "corpus": system.retriever.corpus, "embeddings": system.retriever.embeddings,
             "document_ids": system.retriever.document_ids, "evo_cnt": system.evo_cnt, "failures": dict(FAILURES)}
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def restore(system, path: Path) -> None:
    state = pickle.loads(path.read_bytes())
    system.memories, system.evo_cnt = state["memories"], state["evo_cnt"]
    for name in ("corpus", "embeddings", "document_ids"):
        setattr(system.retriever, name, state[name])
    FAILURES.update(state["failures"])
    assert len(system.memories) == len(system.retriever.corpus) == len(system.retriever.embeddings)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project", required=True)
    p.add_argument("--limit", type=int, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--port", type=int, default=30000)
    p.add_argument("--work_dir", type=Path, required=True)
    a = p.parse_args()
    a.work_dir.mkdir(parents=True, exist_ok=True)
    current, done = a.work_dir / f"project_{a.project}.pkl", a.work_dir / f"project_{a.project}_n{a.limit}.pkl"
    if done.exists():
        return print(f"PROGRESS project {a.project}: already built", flush=True)

    system = RobustAgenticMemorySystem(llm_backend="vllm", llm_model=a.model, sglang_port=a.port)
    call = system.llm_controller.llm.get_completion

    def checked(prompt, temperature=0.7):
        try:
            return call(prompt, temperature=temperature)
        except Exception:
            try:
                requests.get(f"http://localhost:{a.port}/v1/models", timeout=30).raise_for_status()
            except Exception:
                print("ERROR: the model server does not answer; stopping, resume later", flush=True)
                os._exit(3)
            raise  # a single failed call: A-Mem's own handling, counted in failures

    system.llm_controller.llm.get_completion = checked
    if current.exists():
        restore(system, current)
    messages, _ = load(a.project, a.limit)
    start = len(system.memories)
    if start > len(messages):
        sys.exit(f"ERROR: {current} already holds {start} notes, more than {a.limit}")
    print(f"PROGRESS project {a.project}: starting at {start}/{len(messages)}", flush=True)
    t0 = time.time()
    for i in range(start, len(messages)):
        system.add_note(messages[i][0], time=messages[i][1])
        n = i + 1
        if n % SAVE_EVERY == 0 or n == len(messages):
            save(system, current)
            print(f"PROGRESS project {a.project}: {n}/{len(messages)} {time.strftime('%m-%d %H:%M:%S')} "
                  f"{(time.time() - t0) / (n - start):.1f} s/message, failures {dict(FAILURES)}", flush=True)
    shutil.copyfile(current, done.with_suffix(".part"))
    os.replace(done.with_suffix(".part"), done)


if __name__ == "__main__":
    main()
