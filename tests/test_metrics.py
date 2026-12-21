import math

import numpy as np
import pytest

from decision_rag import metrics as m
from decision_rag.calibration import cross_fit_platt, sigmoid


def test_ndcg_counts_relevant_passages_that_were_not_retrieved():
    assert m.ndcg_at_k([True, False], 1) == 1.0
    assert m.ndcg_at_k([False, True], 1) == pytest.approx(1 / math.log2(3))
    assert m.ndcg_at_k([True, False], 2) < 1.0
    assert m.ndcg_at_k([False, False], 1) == 0.0


def test_rank_metrics():
    assert m.reciprocal_rank([False, False, True]) == pytest.approx(1 / 3)
    assert m.recall_at_k([True, False, True], 4, 3) == 0.5


def test_ece_is_zero_for_perfect_and_large_for_overconfident():
    y = np.array([0, 1] * 50)
    assert m.ece(y.astype(float), y) == 0
    assert m.ece(np.full(100, 1.0), y) == pytest.approx(0.5)


def test_auroc_handles_ties():
    y = np.array([0, 0, 1, 1])
    assert m.auroc(np.array([0.1, 0.2, 0.8, 0.9]), y) == 1.0
    assert m.auroc(np.zeros(4), y) == 0.5


def test_coverage_at_risk():
    conf = np.array([0.9, 0.8, 0.7, 0.6])
    correct = np.array([1, 1, 0, 1])
    assert m.coverage_at_risk(conf, correct, 0.0) == 0.5
    assert m.coverage_at_risk(conf, correct, 0.25) == 1.0


def test_platt_scaling_fixes_overconfidence_out_of_fold():
    rng = np.random.default_rng(0)
    x = rng.normal(size=2000)
    y = (rng.random(2000) < sigmoid(x)).astype(int)
    overconfident = sigmoid(5 * x)
    fixed = cross_fit_platt(5 * x, y, np.arange(2000))
    assert m.ece(fixed, y) < 0.05 < m.ece(overconfident, y)
