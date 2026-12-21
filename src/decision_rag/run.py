"""Run a model over the benchmark and store every raw score.

Scoring is separated from analysis: runs take hours on CPU, metrics take seconds.
Runs are resumable, one JSON line per (task, question).
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable
from pathlib import Path

from decision_rag.calibration import logit
from decision_rag.data import Example
from decision_rag.deciders import make
from decision_rag.tasks import listwise_request, pointwise_request, routing_request

TASKS = ("pointwise", "listwise", "routing")


def _pointwise(model, example: Example, cache: dict) -> dict:
    """Score passages one by one. Passages already seen for the question are reused, with
    their original timing, so counterfactual questions only pay for the new passage."""
    todo = [p for p in example.passages if (example.question, p.id) not in cache]
    if hasattr(model, "score"):
        # Cross-encoders score the whole list in one batch, as they would in production.
        t0 = time.perf_counter()
        logits, tokens = model.score(example.question, [p.full_text for p in example.passages])
        return {
            "logits": logits,
            "tokens": tokens,
            "latency_ms": (time.perf_counter() - t0) * 1000,
        }
    for p in todo:
        t0 = time.perf_counter()
        d = model.decide(pointwise_request(example.question, p))
        ms = d.latency_ms or (time.perf_counter() - t0) * 1000
        cache[example.question, p.id] = (d.probabilities["true"], d.input_tokens, ms)
    got = [cache[example.question, p.id] for p in example.passages]
    return {
        "logits": [float(logit(g[0])) for g in got],
        "tokens": sum(g[1] for g in got),
        "latency_ms": sum(g[2] for g in got),
    }


def _choice(model, request: dict) -> dict:
    t0 = time.perf_counter()
    d = model.decide(request)
    ms = d.latency_ms or (time.perf_counter() - t0) * 1000
    return {"probabilities": d.probabilities, "tokens": d.input_tokens, "latency_ms": ms}


def run(
    model_name: str,
    task: str,
    examples: Iterable[Example],
    out: Path,
    limit_s: float | None = None,
    **kwargs,
) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(line)["id"] for line in out.read_text("utf-8").splitlines()}
    todo = [e for e in examples if e.id not in done]
    if task == "routing":
        todo = [e for e in todo if e.corpus == "boe" and e.kind != "gold_removed"]
    if not todo:
        return 0
    model = make(model_name, **kwargs)
    cache: dict = {}
    start = time.monotonic()
    n = 0
    with out.open("a", encoding="utf-8") as fh:
        for e in todo:
            if limit_s and time.monotonic() - start > limit_s:
                break
            if task == "pointwise":
                row = _pointwise(model, e, cache)
            elif task == "listwise":
                row = _choice(model, listwise_request(e))
            else:
                row = _choice(model, routing_request(e.question))
            fh.write(json.dumps({"id": e.id, **row}) + "\n")
            fh.flush()
            n += 1
    return n
