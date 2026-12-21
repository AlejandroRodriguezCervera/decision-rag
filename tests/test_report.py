import json

import numpy as np
import pytest

from decision_rag.data import Example, Passage, save_examples
from decision_rag.report import build, compute


@pytest.fixture
def project(tmp_path):
    """A tiny project where the strong model is always right and the cheap one guesses."""
    base = {"tokens": 100, "latency_ms": 10.0}
    rng = np.random.default_rng(0)
    for corpus, file in (("boe", "boe.jsonl"), ("wikipedia", "wikipedia_es.jsonl")):
        none_kind = "out_of_scope" if corpus == "boe" else "no_relevant"
        examples = []
        for i in range(60):
            ok = i % 2 == 0
            passages = [Passage(f"L{i % 3}#{i}-{j}", "t", "x", ok and j == i % 5) for j in range(5)]
            law = ("ET", "LAU", "LGT")[i % 3] if ok and corpus == "boe" else None
            kind = "answerable" if ok else none_kind
            examples.append(
                Example(f"{corpus}{i}", corpus, kind, f"q{i}", passages, int(ok), law, str(i))
            )
        save_examples(tmp_path / "data" / file, examples)
        raw = tmp_path / "results" / "raw"
        raw.mkdir(parents=True, exist_ok=True)

        def dump(name, rows, raw=raw):
            (raw / name).write_text("\n".join(map(json.dumps, rows)))

        def dump_scores(model, scores, corpus=corpus):
            rows = [{"id": k, "logits": v, **base} for k, v in scores.items()]
            dump(f"{corpus}.pointwise.{model}.jsonl", rows)

        noise = {e.id: rng.normal(size=5).tolist() for e in examples}
        sure = {e.id: [5.0 if p.relevant else -5.0 for p in e.passages] for e in examples}
        dump(
            f"{corpus}.pointwise.mminilm.jsonl",
            [{"id": k, "logits": v, **base} for k, v in noise.items()],
        )
        dump(
            f"{corpus}.pointwise.nemotron-8b.jsonl",
            [{"id": k, "logits": v, **base} for k, v in sure.items()],
        )
        if corpus == "boe":
            laws = ("ET", "LAU", "LGT", "none")
            rows = [
                {
                    "id": e.id,
                    "probabilities": {k: 0.97 if k == (e.law or "none") else 0.01 for k in laws},
                    **base,
                }
                for e in examples
            ]
            dump("boe.routing.nemotron-8b.jsonl", rows)
    return tmp_path


def test_perfect_model_gets_perfect_scores(project):
    tables = compute(project)["tables"]
    best = tables["reranking"].query("model == 'nemotron-8b'")
    assert (best["ndcg@10"] == 1).all()
    strict = tables["abstention"].query("model == 'nemotron-8b'")
    assert (strict["auroc"] == 1).all()
    assert strict["coverage@risk10"].to_numpy() == pytest.approx(0.55, abs=0.02)
    route = tables["routing"].query("model == 'nemotron-8b'").iloc[0]
    assert route["law_accuracy"] == route["out_of_scope_detected"] == 1


def test_cascade_goes_from_cheap_to_strong(project):
    c = compute(project)["tables"]["cascade"].query("corpus == 'boe'")
    assert c["ndcg@10"].iloc[0] < c["ndcg@10"].iloc[-1] == 1
    assert c["mean_latency_ms"].iloc[-1] == 20


def test_build_writes_tables_and_figures(project):
    build(project)
    assert "## Reranking" in (project / "results" / "tables.md").read_text()
    for name in ("reranking", "calibration_boe", "risk_coverage", "cascade"):
        assert (project / "docs" / f"{name}.png").stat().st_size > 10_000
    build(project)
