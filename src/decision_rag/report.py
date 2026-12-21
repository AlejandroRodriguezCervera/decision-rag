"""Turn the raw scores into tables (CSV + Markdown) and a JSON summary.

Nothing here calls a model. Tables only include what has actually been run.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from decision_rag import metrics as m
from decision_rag.calibration import cross_fit_platt, logit, sigmoid
from decision_rag.data import Example, load_examples
from decision_rag.tasks import NONE_KEY

ORDER = ["mminilm", "bge-m3", "d1-600m", "d1-2b", "nemotron-8b", "gemini-decision-2"]
CORPORA = {"boe": "boe.jsonl", "wikipedia": "wikipedia_es.jsonl"}
CASCADE = ("mminilm", "nemotron-8b")


def load_raw(root: Path) -> dict[tuple[str, str, str], dict[str, dict]]:
    raw = {}
    for path in sorted((root / "results" / "raw").glob("*.jsonl")):
        corpus, task, model = path.name.removesuffix(".jsonl").split(".", 2)
        rows = map(json.loads, path.read_text("utf-8").splitlines())
        raw[corpus, task, model] = {r["id"]: r for r in rows}
    return raw


def passage_scores(row: dict, n: int) -> np.ndarray:
    """One score per passage, whatever the prompt format."""
    if "logits" in row:
        return np.array(row["logits"])
    return np.array([row["probabilities"][f"p{i}"] for i in range(1, n + 1)])


def ranked_relevance(example: Example, scores: np.ndarray) -> list[bool]:
    order = np.argsort(-scores, kind="stable")
    return [example.passages[i].relevant for i in order]


def support_confidence(row: dict) -> float:
    """Confidence, as a logit, that some passage answers the question."""
    if "logits" in row:
        return float(max(row["logits"]))
    return float(logit(np.array(1 - row["probabilities"][NONE_KEY])))


def reranking(examples: list[Example], runs: dict) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    answerable = [e for e in examples if e.kind == "answerable"]
    per_query: dict[str, np.ndarray] = {}
    rows = []

    def add(name: str, model: str, prompt: str, order: list[list[bool]]) -> None:
        nd = np.array(
            [m.ndcg_at_k(r, e.n_relevant) for r, e in zip(order, answerable, strict=True)]
        )
        lo, hi = m.bootstrap_ci(nd)
        per_query[name] = nd
        rows.append(
            {
                "model": model,
                "prompt": prompt,
                "ndcg@10": nd.mean(),
                "ndcg_lo": lo,
                "ndcg_hi": hi,
                "mrr@10": np.mean([m.reciprocal_rank(r) for r in order]),
                "hit@1": np.mean([r[0] for r in order]),
                "recall@3": np.mean(
                    [
                        m.recall_at_k(r, e.n_relevant, 3)
                        for r, e in zip(order, answerable, strict=True)
                    ]
                ),
            }
        )

    add("first-stage", "first-stage", "", [[p.relevant for p in e.passages] for e in answerable])
    for (prompt, model), data in runs.items():
        if any(e.id not in data for e in answerable):
            continue
        order = [
            ranked_relevance(e, passage_scores(data[e.id], len(e.passages))) for e in answerable
        ]
        add(f"{model}/{prompt}", model, prompt, order)
    return pd.DataFrame(rows), per_query


def paired_differences(per_query: dict[str, np.ndarray], baseline: str) -> pd.DataFrame:
    rows = []
    for name, values in per_query.items():
        if name == baseline or baseline not in per_query:
            continue
        diff = values - per_query[baseline]
        lo, hi = m.bootstrap_ci(diff)
        rows.append({"model": name, "baseline": baseline, "diff": diff.mean(), "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def passage_calibration(examples: list[Example], data: dict) -> dict | None:
    """Is a relevance score of 0.8 right 80% of the time? One row per judged passage."""
    if any(e.id not in data for e in examples):
        return None
    # Counterfactuals repeat passages already scored for the original question.
    used = [e for e in examples if e.kind != "gold_removed"]
    s = np.concatenate([data[e.id]["logits"] for e in used])
    y = np.array([p.relevant for e in used for p in e.passages], dtype=int)
    g = np.array([e.group for e in used for _ in e.passages])
    raw, cal = sigmoid(s), cross_fit_platt(s, y, g)
    return {
        "ece_raw": m.ece(raw, y),
        "ece_platt": m.ece(cal, y),
        "brier_raw": m.brier(raw, y),
        "brier_platt": m.brier(cal, y),
        "auroc": m.auroc(s, y),
        "_curve": (raw, cal, y),
    }


def abstention(examples: list[Example], data: dict) -> dict | None:
    """Answer only if the evidence supports it.

    ``supported`` asks whether any retrieved passage is relevant. ``correct`` is stricter:
    the passage ranked first is relevant, which is what a cited answer needs.
    """
    if any(e.id not in data for e in examples):
        return None
    conf = np.array([support_confidence(data[e.id]) for e in examples])
    supported = np.array([e.supported for e in examples], dtype=int)
    correct = np.array(
        [ranked_relevance(e, passage_scores(data[e.id], len(e.passages)))[0] for e in examples],
        dtype=int,
    )
    groups = np.array([e.group for e in examples])
    kinds = np.array([e.kind for e in examples])
    cal = cross_fit_platt(conf, supported, groups)
    out = {
        "auroc": m.auroc(conf, supported),
        "ece_raw": m.ece(sigmoid(conf), supported),
        "ece_platt": m.ece(cal, supported),
        "coverage@risk10": m.coverage_at_risk(conf, correct, 0.10),
        "coverage@risk20": m.coverage_at_risk(conf, correct, 0.20),
        "max_useful_coverage": correct.mean(),
        "_curve": m.risk_coverage(conf, correct),
    }
    for kind in ("out_of_scope", "gold_removed", "no_relevant"):
        mask = (supported == 1) | (kinds == kind)
        if (kinds == kind).any():
            out[f"auroc_{kind}"] = m.auroc(conf[mask], supported[mask])
    return out


def routing(examples: list[Example], data: dict) -> dict | None:
    todo = [e for e in examples if e.kind != "gold_removed"]
    if any(e.id not in data for e in todo):
        return None
    pred = [max(data[e.id]["probabilities"].items(), key=lambda kv: kv[1]) for e in todo]
    gold = [e.law if e.kind == "answerable" else NONE_KEY for e in todo]
    hit = np.array([p[0] == g for p, g in zip(pred, gold, strict=True)], dtype=int)
    inside = np.array([g != NONE_KEY for g in gold])
    top2 = [
        g in sorted(data[e.id]["probabilities"], key=data[e.id]["probabilities"].get)[-2:]
        for e, g in zip(todo, gold, strict=True)
    ]
    none_p = np.array([data[e.id]["probabilities"][NONE_KEY] for e in todo])
    return {
        "law_accuracy": hit[inside].mean(),
        "law_top2": np.array(top2)[inside].mean(),
        "out_of_scope_detected": hit[~inside].mean(),
        "false_out_of_scope": np.mean([p[0] == NONE_KEY for p in pred] & inside) / inside.mean(),
        "auroc_out_of_scope": m.auroc(none_p, (~inside).astype(int)),
        "ece": m.ece(np.array([p[1] for p in pred]), hit),
    }


def retrieval_routing(examples: list[Example], data: dict | None) -> dict:
    """Baseline router: the law of the best-ranked article. It cannot say 'none'."""
    todo = [e for e in examples if e.kind == "answerable"]
    law_of = {p.id.split("#")[0]: e.law for e in todo for p in e.passages if p.relevant}
    hits = []
    for e in todo:
        best = 0 if data is None else int(np.argmax(data[e.id]["logits"]))
        hits.append(law_of.get(e.passages[best].id.split("#")[0]) == e.law)
    return {"law_accuracy": np.mean(hits)}


def latency(data: dict, examples: list[Example]) -> dict:
    ids = [e.id for e in examples if e.kind != "gold_removed" and e.id in data]
    ms = np.array([data[i]["latency_ms"] for i in ids])
    tokens = np.mean([data[i]["tokens"] for i in ids])
    return {
        "p50_ms": np.percentile(ms, 50),
        "p95_ms": np.percentile(ms, 95),
        "tokens_per_question": tokens,
    }


def cascade(examples: list[Example], cheap: dict, strong: dict) -> pd.DataFrame:
    """Escalate to the strong model only the questions where the cheap one is least sure."""
    answerable = [e for e in examples if e.kind == "answerable"]

    def score(e: Example, data: dict) -> float:
        rel = ranked_relevance(e, passage_scores(data[e.id], len(e.passages)))
        return m.ndcg_at_k(rel, e.n_relevant)

    a = np.array([score(e, cheap) for e in answerable])
    b = np.array([score(e, strong) for e in answerable])
    top2 = [np.sort(cheap[e.id]["logits"])[-2:] for e in answerable]
    margin = np.array([t[1] - t[0] for t in top2])
    t_cheap = np.array([cheap[e.id]["latency_ms"] for e in answerable])
    t_strong = np.array([strong[e.id]["latency_ms"] for e in answerable])
    order = np.argsort(margin, kind="stable")
    rows = []
    for share in np.linspace(0, 1, 11):
        esc = np.zeros(len(order), dtype=bool)
        esc[order[: round(share * len(order))]] = True
        rows.append(
            {
                "escalated": share,
                "ndcg@10": np.where(esc, b, a).mean(),
                "random_ndcg@10": (1 - share) * a.mean() + share * b.mean(),
                "mean_latency_ms": (t_cheap + esc * t_strong).mean(),
            }
        )
    return pd.DataFrame(rows)


def to_markdown(df: pd.DataFrame, digits: int = 3) -> str:
    def fmt(v) -> str:
        if isinstance(v, float):
            return "" if np.isnan(v) else (f"{v:,.0f}" if abs(v) >= 10 else f"{v:.{digits}f}")
        return str(v)

    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns)
    return head + "\n" + "\n".join("| " + " | ".join(map(fmt, r)) + " |" for r in df.values) + "\n"


def compute(root: Path) -> dict:
    raw = load_raw(root)
    tables: dict[str, list[dict]] = defaultdict(list)
    curves: dict = {}
    for corpus, file in CORPORA.items():
        examples = load_examples(root / "data" / file)
        runs = {
            (task, model): raw[corpus, task, model]
            for task in ("pointwise", "listwise")
            for model in ORDER
            if (corpus, task, model) in raw
        }
        rank, per_query = reranking(examples, runs)
        tables["reranking"] += [{"corpus": corpus, **r} for r in rank.to_dict("records")]
        for base in ("mminilm/pointwise", "bge-m3/pointwise"):
            diffs = paired_differences(per_query, base)
            tables["differences"] += [{"corpus": corpus, **r} for r in diffs.to_dict("records")]
        for (task, model), data in runs.items():
            key = {"corpus": corpus, "model": model, "prompt": task}
            if task == "pointwise" and (c := passage_calibration(examples, data)):
                curves["calibration", corpus, model] = c.pop("_curve")
                tables["calibration"].append({**key, **c})
            if a := abstention(examples, data):
                curves["risk", corpus, model, task] = a.pop("_curve")
                tables["abstention"].append({**key, **a})
            tables["latency"].append({**key, **latency(data, examples)})
        if corpus == "boe":
            cheap = runs.get(("pointwise", "mminilm"))
            tables["routing"].append(
                {"model": "hybrid search", **retrieval_routing(examples, None)}
            )
            if cheap and all(e.id in cheap for e in examples):
                tables["routing"].append({"model": "mminilm", **retrieval_routing(examples, cheap)})
            for model in ORDER:
                data = raw.get((corpus, "routing", model))
                if data and (r := routing(examples, data)):
                    tables["routing"].append({"model": model, **r, **latency(data, examples)})
        pair = [runs.get(("pointwise", name)) for name in CASCADE]
        if all(d and all(e.id in d for e in examples) for d in pair):
            curves["cascade", corpus] = cascade(examples, *pair)
            tables["cascade"] += [
                {"corpus": corpus, **r} for r in curves["cascade", corpus].to_dict("records")
            ]
    return {"tables": {k: pd.DataFrame(v) for k, v in tables.items()}, "curves": curves}


def build(root: Path) -> None:
    result = compute(root)
    out = root / "results"
    parts = []
    for name, df in result["tables"].items():
        df.to_csv(out / f"{name}.csv", index=False, float_format="%.5f")
        parts.append(f"## {name.capitalize()}\n\n{to_markdown(df)}")
    (out / "tables.md").write_text("# Results\n\n" + "\n".join(parts), encoding="utf-8")
    from decision_rag.figures import draw

    draw(result, root / "docs")
    print(f"{len(result['tables'])} tables written to {out}")
