"""Ranking, calibration and selective-prediction metrics."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def ndcg_at_k(relevance: Sequence[bool], n_relevant: int, k: int = 10) -> float:
    """Binary nDCG. ``n_relevant`` counts all relevant items, retrieved or not."""
    dcg = sum(1 / math.log2(i + 2) for i, r in enumerate(relevance[:k]) if r)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(n_relevant, k)))
    return dcg / ideal if ideal else 0.0


def reciprocal_rank(relevance: Sequence[bool], k: int = 10) -> float:
    return next((1 / (i + 1) for i, r in enumerate(relevance[:k]) if r), 0.0)


def recall_at_k(relevance: Sequence[bool], n_relevant: int, k: int) -> float:
    return sum(relevance[:k]) / n_relevant if n_relevant else 0.0


def ece(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error with equal-mass bins.

    Equal-mass rather than equal-width: decision models put most answers near 0 or 1,
    which would leave the middle bins almost empty.
    """
    order = np.argsort(p, kind="stable")
    bins = np.array_split(order, min(n_bins, len(p)))
    return float(sum(len(b) * abs(p[b].mean() - y[b].mean()) for b in bins) / len(p))


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def auroc(score: np.ndarray, y: np.ndarray) -> float:
    """Probability that a random positive outranks a random negative (ties count half)."""
    pos, neg = score[y == 1], score[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def risk_coverage(confidence: np.ndarray, correct: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Error rate among answered questions as the confidence threshold is lowered."""
    order = np.argsort(-confidence, kind="stable")
    n = np.arange(1, len(order) + 1)
    return n / len(order), 1 - np.cumsum(correct[order]) / n


def coverage_at_risk(confidence: np.ndarray, correct: np.ndarray, max_risk: float) -> float:
    """Largest share of questions answered while keeping the error rate below a target."""
    coverage, risk = risk_coverage(confidence, correct)
    ok = coverage[risk <= max_risk]
    return float(ok.max()) if len(ok) else 0.0


def bootstrap_ci(values: np.ndarray, n: int = 5000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (n, len(values)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
